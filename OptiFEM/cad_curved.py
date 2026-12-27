"""Checked quadratic geometry from a conforming assembly, with per-face audits."""

from dataclasses import dataclass

import numpy as np

from .cad_projection import distance_query
from .cad_verification import CheckedAssembly, checked_cad_mesh
from .core.tetrahedra import TetrahedralMesh
from .meshes import from_tetrahedra
from .space import FunctionSpace


@dataclass(frozen=True)
class CurvedAssembly:
    """The linear precursor, final Tet10 space and final geometric checks in SI."""

    linear: CheckedAssembly
    space: FunctionSpace
    min_jacobian_m3: float
    volume_errors: dict[str, float]
    area_errors: dict[int, float]
    deviations_m: dict[int, float]


def checked_curved_mesh(*, cad, regions, spacing, volume_rtol=0.01, face_rtol=0.01, max_deviation=None, **options):
    """Elevate a checked mesh on the live CAD, including bonded interfaces.

    Both linear and quadratic geometry must meet the specified limits.
    Mean ratio and optional nonlocal intersection checks apply to the
    linear precursor. The determinant test covers every quadratic cell.
    """
    if options.get("optimize_passes"):
        raise ValueError("Interior flips cannot be combined with CAD order elevation.")
    if face_rtol is None:
        raise ValueError("Provide a face area tolerance.")
    linear = checked_cad_mesh(cad=cad, regions=regions, spacing=spacing, volume_rtol=volume_rtol, face_rtol=face_rtol, max_deviation=max_deviation, **options)
    model = cad.model
    mesh = model.mesh
    mesh.setOrder(2)
    raw = TetrahedralMesh.from_gmsh(model=model, scale=cad.unit)
    if raw.cells.shape != (len(linear.space.cells), 10) or raw.names != linear.space.region_names or not np.array_equal(raw.labels, linear.space.cell_labels):
        raise ValueError("Quadratic elevation changed material ownership or cell count.")
    if not raw.topology()["valid"]:
        raise ValueError("Invalid quadratic mesh topology.")
    lower = raw.jacobian_bounds()[:, 0]
    diameter = np.max(np.ptp(raw.points[raw.cells], axis=1), axis=1)
    unresolved = lower <= 64 * np.finfo(float).eps * diameter**3
    if np.any(unresolved):
        raise ValueError(f"Uncertified curved Jacobian on {np.count_nonzero(unresolved)} cells. Refine the linear precursor.")
    space = from_tetrahedra(mesh=raw)
    volumes = np.bincount(space.cell_labels, weights=space.measures)
    errors = {}
    for name, part in linear.parts.items():
        value = float(abs(volumes[space.region_names.index(name)] / part.cad_volume - 1))
        if not value <= volume_rtol:
            raise ValueError(f"Curved volume error {value:g} on {name}.")
        errors[name] = value

    # Integrate each curved Tri6 surface using Gmsh's reference triangle.
    # Shared interfaces are audited once. Area quadrature is approximate.
    uv, w = mesh.getIntegrationPoints(9, "Gauss6")
    areas = {}
    deviations = {}
    for _, face in model.getBoundary(model.getEntities(3), combined=False, oriented=False):
        if face in areas:
            continue
        kinds, elements, _ = mesh.getElements(2, face)
        if list(kinds) != [9] or not len(elements[0]):
            raise ValueError(f"Missing quadratic triangles on face {face}.")
        _, jac, xyz = mesh.getJacobians(9, uv, face)
        if len(jac) != len(elements[0]) * len(w) or not np.all(jac > 0) or xyz.size != 3 * len(jac):
            raise ValueError(f"Invalid surface Jacobians on face {face}.")
        area = float((jac.reshape(-1, len(w)) @ w).sum())
        error = abs(area / cad.occ.getMass(2, face) - 1)
        if not error <= face_rtol:
            raise ValueError(f"Curved area error {error:g} on face {face}.")
        query = distance_query(model, face)
        points = xyz.reshape(-1, 3)
        deviation = max(float(query(points[j : j + 8192]).max()) for j in range(0, len(points), 8192)) * cad.unit
        if max_deviation is not None and deviation > max_deviation:
            raise ValueError(f"Curved deviation {deviation:g} m on face {face}.")
        areas[face] = error
        deviations[face] = deviation
    return CurvedAssembly(linear, space, float(lower.min()), errors, areas, deviations)
