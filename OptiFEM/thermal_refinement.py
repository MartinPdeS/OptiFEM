"""Residual-based mesh adaptation for isotropic steady conduction."""

from dataclasses import dataclass
from itertools import combinations
from numbers import Integral, Real

import numpy as np

from .mesh_checks import _facets
from .space import FunctionSpace


@dataclass(frozen=True)
class ThermalStep:
    """Cell scores refer to the input mesh. New cells retain parent indices."""

    space: FunctionSpace
    indicators: np.ndarray
    marked: np.ndarray
    budget_limited: bool


def _values(data, n, name, scalar=True):
    a = np.asarray(data)
    if a.dtype.kind not in "iuf" or a.shape != (n,) and not (scalar and a.ndim == 0) or not np.isfinite(a).all():
        raise ValueError(f"Expected finite real {name} with {n} entries.")
    return np.broadcast_to(a.astype(float), (n,))


def _diameter_squared(x):
    return np.maximum.reduce([np.sum((x[:, i] - x[:, j]) ** 2, axis=1) for i, j in combinations(range(x.shape[1]), 2)])


def thermal_indicators(*, mesh, temperature, conductivity=1.0, source=0.0):
    """Squared residual scores for linear triangles or tetrahedra with fixed wall temperatures.

    Supply nodal temperatures and scalar or per-cell positive conductivity
    and volumetric heat source. Use cell RMS source values for varying loads.
    Natural boundary residuals and contact resistance are excluded.
    """
    p, c = mesh.points, mesh.cells
    d = p.shape[1]
    if d not in (2, 3) or c.shape[1] != d + 1:
        raise ValueError("Expected linear triangles or tetrahedra.")
    t = _values(temperature, len(p), "temperature", False)
    k = _values(conductivity, len(c), "conductivity")
    f = _values(source, len(c), "source")
    if np.any(k <= 0):
        raise ValueError("Expected positive conductivity.")
    x = p[c]
    gradient = np.linalg.solve(x[:, 1:] - x[:, :1], (t[c[:, 1:]] - t[c[:, :1]])[..., None])[..., 0]
    flux = gradient * k[:, None]
    score = mesh.measures * _diameter_squared(x) * f**2 / k
    faces, _, _, counts, owners = _facets(c)
    if np.any(counts > 2):
        raise ValueError("Nonmanifold facet.")
    y = p[faces[counts == 2]]
    left, right = owners.T
    edge = y[:, 1] - y[:, 0]
    normal = np.column_stack((-edge[:, 1], edge[:, 0])) if d == 2 else np.cross(edge, y[:, 2] - y[:, 0]) / 2
    # The normal includes the facet measure. Share each jump equally.
    jump = np.einsum("ij,ij->i", flux[left] - flux[right], normal)
    weight = np.sqrt(_diameter_squared(y)) / np.linalg.norm(normal, axis=1)
    term = 0.5 * weight * jump**2 / np.maximum(k[left], k[right])
    for owner in (left, right):
        np.add.at(score, owner, term)
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite residual. Check units, temperatures and mesh quality.")
    return score


def refine_thermal(*, mesh, temperature, conductivity=1.0, source=0.0, fraction=0.5, max_cells=100000):
    """Bisect cells covering the requested share of squared residuals.

    Predict conformity splits before allocating the child mesh. An unchanged mesh has an empty marked array.
    Reassemble and solve on the returned mesh before the next step.
    """
    if isinstance(fraction, bool) or not isinstance(fraction, Real) or not 0 < fraction <= 1:
        raise ValueError("Expected fraction in (0, 1].")
    if isinstance(max_cells, bool) or not isinstance(max_cells, Integral) or max_cells < len(mesh.cells):
        raise ValueError("max_cells must accommodate the input mesh.")
    scores = thermal_indicators(mesh=mesh, temperature=temperature, conductivity=conductivity, source=source)
    return _refine_scores(mesh=mesh, scores=scores, fraction=fraction, max_cells=max_cells)


def _refine_scores(*, mesh, scores, fraction, max_cells, max_nodes=None):
    ranked = np.argsort(-scores, kind="stable")
    if not scores.size or scores[ranked[0]] == 0:
        return ThermalStep(mesh, scores, ranked[:0], False)
    cumulative = np.cumsum(scores[ranked] / scores[ranked[0]])
    count = int(np.searchsorted(cumulative, fraction * cumulative[-1])) + 1
    accepted = 0
    if max_cells > len(scores):
        limit = min(int(max_cells), int(np.iinfo(np.int32).max))
        indices = ranked[:count].astype(np.int32)
        if max_nodes is None:
            accepted = mesh._space.refinement_prefix(indices, limit)
        else:
            accepted = mesh._space.refinement_prefix(indices, limit, min(int(max_nodes), int(np.iinfo(np.int32).max)))
    marked = ranked[:accepted]
    result = mesh.refine(marked=marked) if accepted else mesh
    if len(result.cells) > max_cells or (max_nodes is not None and len(result.points) > max_nodes):
        raise RuntimeError("Refinement exceeded the predicted mesh budget.")
    return ThermalStep(result, scores, marked, accepted < count)
