"""Generate tetrahedra for separated spheres with measured interface tolerances."""

from dataclasses import dataclass
from itertools import combinations
from math import pi
import numpy as np
from .mesh_checks import _facets
from .meshes import Sample, _geometry, _length
from .space import FunctionSpace


@dataclass(frozen=True)
class SphereMeasure:
    """Measured values for one material, with lengths in metres."""

    name: str
    target_spacing: float
    facets: int
    volume: float
    relative_volume_error: float
    max_deviation: float


@dataclass(frozen=True)
class FitStep:
    """One completed generation pass."""

    cells: int
    minimum_quality: float
    regions: tuple[SphereMeasure, ...]


@dataclass(frozen=True)
class SphereFit:
    """Accepted linear space and the complete sequence of measurements."""

    space: FunctionSpace
    history: tuple[FitStep, ...]


class FitError(RuntimeError):
    """No accepted mesh. History contains only completed passes."""

    def __init__(self, message, history):
        super().__init__(message)
        self.history = tuple(history)


def _radial_error(triangles):
    """Maximum absolute deviation from a unit sphere over entire flat triangles."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    norm = np.linalg.norm(normal, axis=1)
    if np.any(norm == 0) or not np.isfinite(norm).all():
        raise ValueError("Degenerate interface triangle.")
    normal /= norm[:, None]
    # The farthest point is a vertex. The nearest point is either the
    # plane projection of zero or the nearest point of a closed edge.
    inside = np.ones(len(a), dtype=bool)
    nearest = np.full(len(a), np.inf)
    for p, q in ((a, b), (b, c), (c, a)):
        d = q - p
        inside &= np.sum(np.cross(p, q) * normal, axis=1) >= 0
        t = np.clip(-np.sum(p * d, axis=1) / np.sum(d * d, axis=1), 0, 1)
        nearest = np.minimum(nearest, np.linalg.norm(p + t[:, None] * d, axis=1))
    nearest[inside] = abs(np.sum(a[inside] * normal[inside], axis=1))
    return float(max(1 - nearest.min(), np.linalg.norm(triangles, axis=2).max() - 1))


def _measure(space, label, name, center, radius, spacing):
    mask = space.cell_labels == label
    cells = space.cells[mask]
    faces, order, starts, counts, _ = _facets(cells)
    boundary = counts == 1
    facets = faces[boundary]
    if not len(facets) or np.any(counts > 2):
        raise ValueError(f"Invalid surface incidence for {name}.")
    # Require a closed, star-shaped boundary viewed from the prescribed
    # center. A missing patch or an internal cavity invalidates the fit.
    edges = np.sort(facets[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    if np.any(np.unique(edges, axis=0, return_counts=True)[1] != 2):
        raise ValueError(f"Non-manifold surface for {name}.")
    triangles = (space.points[facets] - center) / radius
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    # _facets enumerates combinations in reverse order of omitted vertex.
    owner = order[starts[boundary]]
    opposite = (space.points[cells[owner // 4, 3 - owner % 4]] - center) / radius
    if np.any(np.sum(a * normal, axis=1) * np.sum((a - opposite) * normal, axis=1) <= 0):
        raise ValueError(f"Interface for {name} folds or does not enclose its center.")
    volume = float(space.measures[mask].sum())
    return SphereMeasure(name, spacing, len(facets), volume, abs(volume / (4 * pi * radius**3 / 3) - 1), radius * _radial_error(triangles))


def fitted_sphere_mesh(*, size, spheres, resolution, relative_volume_error, max_deviation, origin=(0, 0, 0), max_cells=1_000_000, max_passes=5, workers=1, optimize=0, gap_intervals=2):
    """Fit disjoint spheres inside a box and verify every material independently.

    Supply a mapping from material name to (center, radius). All lengths,
    including max_deviation, are in metres. relative_volume_error is a
    fraction. FitError reports exhausted budgets or unresolved tolerances.
    """
    if not spheres or type(max_passes) is not int or max_passes < 1:
        raise ValueError("Supply at least one sphere and a positive integer pass limit.")
    if max_cells is None:
        raise ValueError("A finite max_cells budget is required.")
    eps = _length(value=relative_volume_error)
    deviation = _length(value=max_deviation)
    if not 0 < eps < 1 or deviation <= 0:
        raise ValueError("Require relative_volume_error in (0,1) and positive max_deviation in metres.")
    lower = _geometry(values=origin, name="origin")
    lengths = _geometry(values=size, name="size")
    upper = lower + lengths
    sample = Sample(size=lengths, origin=lower)
    sample.feature_sizing(intervals=gap_intervals)
    regions = {}
    targets = {}
    for name, (position, r) in spheres.items():
        center = _geometry(values=position, name="center").copy()
        radius = _length(value=r)
        if radius <= 0 or np.any(center - radius <= lower) or np.any(center + radius >= upper):
            raise ValueError(f"Sphere {name} must have positive radius and clear every box wall.")
        sample.add_sphere(name=name, center=center, radius=radius)
        regions[name] = center, radius
        targets[name] = radius / 4
    for first, second in combinations(regions, 2):
        a, r = regions[first]
        b, s = regions[second]
        if np.linalg.norm(a - b) <= r + s:
            raise ValueError(f"Spheres {first} and {second} touch or overlap. Use explicit Boolean geometry.")
    history = []
    for _ in range(max_passes):
        try:
            space = sample.mesh(resolution=resolution, workers=workers, optimize=optimize, max_cells=max_cells)
        except OverflowError as error:
            raise FitError(f"Cell budget exceeded on pass {len(history) + 1}. {error}", history) from error
        if not np.isclose(space.measures.sum(), np.prod(lengths), rtol=1e-10, atol=0):
            raise FitError("Box volume mismatch. Check coordinates and spacing.", history)
        metrics = tuple(_measure(space, i, name, center, radius, targets[name]) for i, (name, (center, radius)) in enumerate(regions.items(), 1))
        history.append(FitStep(len(space.cells), float(space.cell_quality.min()), metrics))
        failed = []
        for m in metrics:
            factor = max(m.relative_volume_error / eps, m.max_deviation / deviation)
            if factor > 1:
                failed.append(m.name)
                # Chord and volume errors scale approximately as h². Limit
                # each change and remeasure rather than assuming this law.
                targets[m.name] *= float(np.clip(0.9 / np.sqrt(factor), 0.3, 0.75))
                sample.refine_interface(name=m.name, resolution=targets[m.name])
        if not failed:
            return SphereFit(space, tuple(history))
        del space
    raise FitError(f"Geometry tolerance unmet for {failed} after {max_passes} passes. Inspect history and increase the budget.", history)
