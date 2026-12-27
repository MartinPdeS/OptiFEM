"""Measure and limit straight cell chords through a specified material."""

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np

from .space import FunctionSpace


@dataclass(frozen=True)
class ProbeFit:
    """The measured maximum chord per pass in metres and the original cell map."""

    space: FunctionSpace
    parent_cells: np.ndarray
    maxima: tuple[float, ...]
    status: str


def _chords(mesh, start, end, region):
    # Clip the segment in barycentric coordinates. Include both owners
    # when a probe runs along a shared facet, so neither cell is missed.
    delta = end - start
    length = np.linalg.norm(delta)
    tol = 128 * np.finfo(float).eps
    low, high = np.minimum(start, end), np.maximum(start, end)
    owners = []
    spans = []
    for base in range(0, len(mesh.cells), 16384):
        cells = mesh.cells[base : base + 16384]
        x = mesh.points[cells]
        active = np.flatnonzero(((x.min(axis=1) <= high) & (x.max(axis=1) >= low)).all(axis=1))
        if not len(active):
            continue
        v = x[active]
        offsets = np.stack((start - v[:, 0], end - v[:, 0]), axis=2)
        bary = np.linalg.solve((v[:, 1:] - v[:, :1]).transpose(0, 2, 1), offsets)
        bary = np.concatenate((bary, 1 - bary.sum(axis=1, keepdims=True)), axis=1)
        if not np.isfinite(bary).all():
            raise ValueError("Nonfinite barycentric coordinates.")
        bary[np.abs(bary) < tol] = 0
        a, b = bary.transpose(2, 0, 1)
        slope = b - a
        crossing = np.divide(-a, slope, out=np.zeros_like(a), where=slope != 0)
        lo = np.maximum(0, np.where(slope > 0, crossing, -np.inf).max(axis=1))
        hi = np.minimum(1, np.where(slope < 0, crossing, np.inf).min(axis=1))
        valid = (hi > lo + tol) & ~((slope == 0) & (a < 0)).any(axis=1)
        owners.append(base + active[valid])
        spans.append(np.column_stack((lo[valid], hi[valid])))
    if not owners:
        raise ValueError("Segment misses the domain.")
    ids = np.concatenate(owners)
    intervals = np.vstack(spans)
    ordered = intervals[np.argsort(intervals[:, 0])]
    if np.any(np.r_[ordered[:, 0], 1] - np.r_[0, np.maximum.accumulate(ordered[:, 1])] > 1e-10):
        raise ValueError("Segment is not covered continuously by the mesh.")
    keep = mesh.cell_labels[ids] == region
    if not np.any(keep):
        raise ValueError("No measurable intersection with the requested region.")
    return ids[keep], length * (intervals[keep, 1] - intervals[keep, 0])


def refine_probe(*, mesh, start, end, region, max_chord, max_cells=100000, max_nodes=100000, max_passes=12):
    """Refine a straight material probe in a conforming linear 2D or 3D mesh.

    Coordinates and max_chord are in metres. Only status 'satisfied'
    means the measured bound was met along this segment. Bisections
    preserve the original faceted geometry, including its initial errors.
    """
    if mesh.order != 1 or region not in mesh.region_names:
        raise ValueError("Expected linear cells and a known region name.")
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in (max_cells, max_nodes, max_passes)) or len(mesh.cells) > max_cells or len(mesh.points) > max_nodes:
        raise ValueError("Expected positive budgets covering the initial mesh.")
    coords = np.asarray([start, end])
    if coords.shape != (2, mesh.points.shape[1]) or coords.dtype.kind not in "iuf" or not np.isfinite(coords).all():
        raise ValueError("Expected two finite coordinate vectors.")
    start, end = coords.astype(float)
    if not 0 < np.linalg.norm(end - start) < np.inf or isinstance(max_chord, bool) or not isinstance(max_chord, Real) or not 0 < max_chord < np.inf:
        raise ValueError("Expected a nonzero probe and finite positive chord limit.")
    original = np.arange(len(mesh.cells))
    maxima = []
    label = mesh.region_names.index(region)
    limit = int(np.iinfo(np.int32).max)
    for i in range(max_passes):
        ids, chords = _chords(mesh, start, end, label)
        maxima.append(float(chords.max()))
        if maxima[-1] <= max_chord:
            return ProbeFit(mesh, original, tuple(maxima), "satisfied")
        if i + 1 == max_passes:
            break
        order = np.argsort(-chords, kind="stable")
        marked = ids[order[chords[order] > max_chord]].astype(np.int32)
        count = mesh._space.refinement_prefix(marked, min(int(max_cells), limit), min(int(max_nodes), limit))
        if not count:
            return ProbeFit(mesh, original, tuple(maxima), "budget_reached")
        mesh = mesh.refine(marked=marked[:count])
        original = original[mesh.parent_cells]
    return ProbeFit(mesh, original, tuple(maxima), "pass_limit")
