"""Steady heat conduction between opposite planar electrodes of a checked assembly."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .mesh_checks import _facets
from .mixed import ConstrainedSystem


@dataclass(frozen=True)
class ConductionResult:
    """Absolute temperatures, positive through heat, and relative endpoint imbalance."""

    values: np.ndarray
    heat_W: float
    resistance_K_W: float
    imbalance: float
    active_nodes: tuple[int, int]


def _components(mesh, ends):
    # Union only through complete faces. A shared vertex must not conduct
    # between otherwise disconnected bodies.
    cells = mesh.cells
    pairs = _facets(cells)[-1]
    roots = np.arange(len(cells))
    while len(pairs):
        a, b = roots[pairs].T
        np.minimum.at(roots, np.maximum(a, b), np.minimum(a, b))
        while np.any(roots[roots] != roots):
            roots = roots[roots]
        pairs = pairs[roots[a] != roots[b]]
    owners = np.empty(len(mesh.points), dtype=np.intp)
    owners[cells] = roots[:, None]
    if np.any(owners[cells] != roots[:, None]):
        raise ValueError("Isolated point or edge contact. Require a bonded face or positive clearance.")
    components = np.unique(roots)
    if any(not np.array_equal(np.unique(owners[nodes]), components) for nodes in ends):
        raise ValueError("Every disconnected component must reach both end planes. Check the axis and bonds.")


def solve_cad_conduction(*, mesh, conductivity, axis=2, start=300.0, end=310.0):
    """Solve on a checked linear tetrahedral space in metres.

    Supply a positive scalar or one conductivity per material name in W/(m K).
    Prescribe the global minimum and maximum axis planes in K. Unassigned
    surfaces are insulated and shared faces are perfectly bonded.
    """
    if mesh.order != 1 or mesh.points.shape[1] != 3:
        raise ValueError("Expected a checked linear tetrahedral space.")
    if isinstance(axis, bool) or not isinstance(axis, Integral) or not 0 <= axis < 3:
        raise ValueError("Choose axis 0, 1 or 2.")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not 0 <= v < np.inf for v in (start, end)) or start == end:
        raise ValueError("Use distinct finite nonnegative end temperatures in K.")
    if isinstance(conductivity, Mapping):
        names = {mesh.region_names[i] for i in np.unique(mesh.cell_labels)}
        if set(conductivity) != names:
            raise ValueError(f"Specify conductivity for exactly these materials: {sorted(names)}.")
        labels = mesh.cell_labels
        props = list(conductivity.values())
    else:
        props = [conductivity]
        labels = None
    if any(isinstance(v, bool) or not isinstance(v, Real) or not 0 < v < np.inf for v in props):
        raise ValueError("Conductivity must be positive and finite in W/(m K).")
    k = float(props[0]) if labels is None else np.array([conductivity.get(name, 0.0) for name in mesh.region_names], dtype=float)[labels]
    x = mesh.points[:, axis]
    span = float(np.ptp(x))
    tol = max(span * 1e-10, 32 * np.finfo(float).eps * abs(x).max())
    if not 0 < tol < span * 1e-5:
        raise ValueError("Unresolved terminal separation. Recenter or rescale the model.")
    faces = mesh.boundary_facets
    ends = tuple(np.unique(faces[np.all(abs(x[faces] - side) <= tol, axis=1)]) for side in (x.min(), x.max()))
    if not all(map(len, ends)):
        raise ValueError("No complete planar terminal at one or both extremes. Select another axis.")
    _components(mesh, ends)
    counts = tuple(map(len, ends))
    # Solve for a unit difference to avoid subtracting large absolute temperatures.
    matrix = mesh.stiffness(coefficient=k)
    system = ConstrainedSystem(matrix=matrix, dofs=np.concatenate(ends), values=np.repeat([0.0, 1.0], counts))
    result = system.solve(rhs=np.zeros(len(x)))
    incoming = float(result.residual[ends[1]].sum())
    outgoing = -float(result.residual[ends[0]].sum())
    energy = float(result.values @ (matrix @ result.values))
    if not all(0 < v < np.inf for v in (energy, incoming, outgoing)):
        raise ValueError("No finite positive heat path. Check materials and contacts.")
    balance = abs(incoming - outgoing) / incoming
    if max(balance, abs(energy / incoming - 1), float(result.relative_residual[0])) > 1e-7:
        raise ValueError("Heat balance or solver residual exceeded 1e-7. Check material contrast and mesh quality.")
    delta = float(end) - float(start)
    values = float(start) + delta * result.values
    heat = incoming * abs(delta)
    if not 0 < heat < np.inf or not 0 < 1 / incoming < np.inf or not np.isfinite(values).all() or values.min() < 0:
        raise ValueError("Nonphysical heat solution. Check temperature range and element quality.")
    values.flags.writeable = False
    return ConductionResult(values, heat, 1 / incoming, balance, counts)
