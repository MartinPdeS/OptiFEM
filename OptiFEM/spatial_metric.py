"""Spatially varying tensor sizing and continuous P1 field transfer."""

from dataclasses import dataclass
from numbers import Real

import numpy as np

from .core.tetrahedra import TetrahedralMesh
from .mesh_checks import validate_mesh
from .meshes import from_tetrahedra
from .space import FunctionSpace


@dataclass(frozen=True)
class SpatialRefinement:
    """The parent index maps every new cell directly to the input space."""

    space: FunctionSpace
    parent: np.ndarray
    nodal: np.ndarray | None
    intersections_checked: bool


def hessian_metric(*, hessian, atol, max_spacing):
    """Make a metric callback from the physical Hessian of a scalar field.

    For a constant Hessian the edge criterion controls P1 interpolation
    error to atol. A varying Hessian gives a sampled sizing heuristic.
    """
    if not callable(hessian) or any(isinstance(v, bool) or not isinstance(v, Real) or not 0 < v < np.inf for v in (atol, max_spacing)):
        raise ValueError("Provide a Hessian callback, positive tolerance and spacing in metres.")

    def metric(x, labels):
        h = np.asarray(hessian(x, labels))
        if h.shape not in ((3, 3), (len(x), 3, 3)) or h.dtype.kind not in "iuf" or not np.isfinite(h).all() or not np.allclose(h, np.swapaxes(h, -1, -2), rtol=1e-12, atol=0):
            raise ValueError("Expected finite symmetric Hessian matrices.")
        eigenvalues, axes = np.linalg.eigh(h.astype(float, copy=False))
        # Sum of the six barycentric pair products is at most 3/8.
        weights = np.maximum((1.0 / float(max_spacing)) ** 2, abs(eigenvalues) * (3.0 / 16.0) / atol)
        tensor = (axes * weights[..., None, :]) @ np.swapaxes(axes, -1, -2)
        return 0.5 * tensor + 0.5 * np.swapaxes(tensor, -1, -2)

    return metric


def refine_spatial(*, mesh, field, max_cells, rounds=12, minimum_ratio=0.0, nodal=None, intersections=True):
    """Refine Tet4 geometry, checking topology and each original cell volume.

    field(x, labels) returns one SPD metric per edge midpoint or a common
    tensor in inverse square metres. Rebuild selections on the new space.
    Set intersections=False only for trusted meshes to skip nonlocal tests.
    """
    if mesh.points.shape[1] != 3 or mesh.cells.shape[1] != 4:
        raise ValueError("Spatial refinement requires linear tetrahedra.")
    validate_mesh(points=mesh.points, cells=mesh.cells, require_positive=True, intersections=intersections)
    source = TetrahedralMesh(points=mesh.points, cells=mesh.cells, labels=mesh.cell_labels, names=mesh.region_names)
    fine, parent, values = source.adapt_field(field=field, max_cells=max_cells, rounds=rounds, minimum_ratio=minimum_ratio, nodal=nodal)
    if fine is source:
        return SpatialRefinement(mesh, parent, values, intersections)
    validate_mesh(points=fine.points, cells=fine.cells, require_positive=True, intersections=intersections)
    space = from_tetrahedra(mesh=fine)
    if not np.allclose(np.bincount(parent, weights=space.measures, minlength=len(mesh.cells)), mesh.measures, rtol=1e-10, atol=0) or not np.array_equal(space.cell_labels, mesh.cell_labels[parent]):
        raise ValueError("Spatial refinement changed parent volumes or material labels.")
    return SpatialRefinement(space, parent, values, intersections)
