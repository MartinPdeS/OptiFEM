"""Conforming Cartesian block sweeps controlled by anisotropic metrics."""

from dataclasses import dataclass
from math import ceil, isfinite, log, prod
from numbers import Integral, Real

import numpy as np

from .hybrid import Block, HybridMesh, _axis, mapped_mesh


@dataclass(frozen=True)
class MetricBlocks:
    """The mesh blocks follow C order on block_shape = (nz, ny, nx)."""

    mesh: HybridMesh
    axes: tuple[np.ndarray, ...]
    block_shape: tuple[int, int, int]
    max_metric_length: float
    max_growth: float
    min_jacobian: float
    planes: tuple[np.ndarray, ...]
    metric: np.ndarray


def _positive(value):
    return not isinstance(value, bool) and isinstance(value, Real) and isfinite(value) and value > 0


def _metric(metric, shape):
    data = np.asarray(metric)
    if data.shape not in ((3, 3), (*shape, 3, 3)) or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError("Expected a finite real 3x3 metric globally or per (z,y,x) block.")
    data = data.astype(float)
    if not np.allclose(data, data.swapaxes(-1, -2), rtol=1e-13, atol=0):
        raise ValueError("The metric must be symmetric.")
    data = 0.5 * data + 0.5 * data.swapaxes(-1, -2)
    diagonal = data.diagonal(axis1=-2, axis2=-1)
    if not np.all(diagonal > 0):
        raise ValueError("Expected a positive definite metric.")
    inverse = 1 / np.sqrt(diagonal)
    spectrum = np.linalg.eigvalsh(inverse[..., :, None] * data * inverse[..., None, :])
    if not np.all(spectrum[..., 0] > 64 * np.finfo(float).eps):
        raise ValueError("Expected a numerically positive definite metric.")
    # H M H <= I for the diagonal step matrix H, even for rotated tensors.
    limits = inverse / np.sqrt(spectrum[..., -1, None])
    return np.broadcast_to(data, (*shape, 3, 3)), np.broadcast_to(limits, (*shape, 3))


def _fill(length, maximum, left, right, growth, minimum, budget):
    # Maximal admissible spacing envelope given endpoint limits. Find the
    # smallest count covering the entire free span, then scale it to fit.
    if length > maximum * budget or minimum > budget:
        raise ValueError("Metric or gap sampling exceeds max_cells.")
    low = max(minimum, ceil(length / maximum))

    def widths(n):
        positions = np.arange(n) * log(growth)
        envelope = np.minimum(log(left) + positions, log(right) + positions[::-1])
        return np.exp(np.minimum(log(maximum), envelope))

    high = low
    while widths(high).sum() < length * (1 - 1e-14):
        if high >= budget:
            raise ValueError("Grading requires more intervals than max_cells.")
        low, high = high + 1, min(2 * high, budget)
    while low < high:
        n = (low + high) // 2
        if widths(n).sum() >= length * (1 - 1e-14):
            high = n
        else:
            low = n + 1
    w = widths(low)
    return w * (length / w.sum())


def _grade(axis, anchors, limits, layers, minimum, growth, budget):
    spans = np.diff(anchors)
    fixed = []
    caps = np.repeat(limits[:, None], 2, axis=1)
    for i, length in enumerate(spans):
        left = layers.get((axis, i, 1), np.empty(0))
        right = layers.get((axis, i + 1, -1), np.empty(0))
        room = length - left.sum() - right.sum()
        if room <= 0:
            raise ValueError(f"Opposing layers collide in {axis} span {i}. Reduce first thickness or count.")
        for side, wall in enumerate((left, right)):
            if len(wall):
                if wall[-1] > limits[i] * (1 + 1e-12):
                    raise ValueError(f"Layer in {axis} span {i} exceeds the metric. Reduce thickness or growth.")
                caps[i, side] = min(caps[i, side], wall[-1] * growth)
        fixed.append((left, right, room))

    # Couple spans through their common planes. Only reduce the coarser
    # unconstrained endpoint. Never rescale a prescribed wall layer.
    for _ in range(64):
        result, owners = [anchors[:1]], []
        remaining = budget
        for i, (left, right, room) in enumerate(fixed):
            remaining -= len(left) + len(right)
            free = _fill(room, limits[i], *caps[i], growth, max(1, minimum - len(left) - len(right)), remaining)
            if (len(left) and free[0] * growth < left[-1] * (1 - 1e-10)) or (len(right) and free[-1] * growth < right[-1] * (1 - 1e-10)):
                raise ValueError(f"Insufficient transition space in {axis} span {i}. Reduce layer thickness or increase max_growth.")
            remaining -= len(free)
            result.extend((anchors[i] + np.cumsum(left), anchors[i] + left.sum() + np.cumsum(free)[:-1], anchors[i + 1] - np.cumsum(right)[::-1], anchors[i + 1 : i + 2]))
            owners.extend([i] * (len(left) + len(right) + len(free)))
        grid = _axis(np.concatenate(result))
        owners = np.asarray(owners)
        intervals = np.diff(grid)
        changed = False
        for j in np.flatnonzero(np.diff(owners)):
            a, b = intervals[j : j + 2]
            if max(a, b) <= min(a, b) * growth * (1 + 1e-10):
                continue
            i, side = (owners[j], 1) if a > b else (owners[j + 1], 0)
            if len(fixed[i][side]):
                raise ValueError(f"Fixed rows at {axis} span {i} violate max_growth. Adjust the adjoining boundary layers.")
            caps[i, side] = min(caps[i, side], min(a, b) * growth)
            changed = True
        if not changed:
            return grid, owners
    raise ValueError(f"Grading did not stabilize along {axis}. Relax max_growth or revise the block spacing.")


def metric_blocks(*, x, y, z, metric, layers=None, gap_intervals=2, max_growth=1.5, max_cells=500000) -> MetricBlocks:
    """Sweep a rectangular partition in metres with one SPD metric per block.

    Metric units are inverse square metres. Order block arrays by z, y, x.
    A layer key (axis, plane_index, side) selects a whole plane and direction
    +1 or -1. Its value is (first_thickness_m, count, geometric_growth).
    """
    axes = tuple(_axis(a) for a in (x, y, z))
    shape = tuple(len(axis) - 1 for axis in axes[::-1])
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (max_cells, gap_intervals)) or not _positive(max_growth) or max_growth < 1:
        raise ValueError("Expected positive interval and cell counts and max_growth >= 1.")
    budget = min(int(max_cells), 2**31 // 64)
    if prod(shape) * int(gap_intervals) ** 3 > budget:
        raise ValueError("Block count and gap_intervals exceed max_cells.")
    tensors, sizes = _metric(metric, shape)
    walls = {}
    if layers is not None and not isinstance(layers, dict):
        raise ValueError("Provide a dictionary of wall settings.")
    reserved = dict.fromkeys("xyz", 0)
    for key, spec in (layers or {}).items():
        if not isinstance(key, tuple) or len(key) != 3 or key[0] not in ("x", "y", "z") or not isinstance(spec, (tuple, list)) or len(spec) != 3:
            raise ValueError("Use (axis, plane_index, side) and (first, count, growth) for each layer.")
        axis, plane, side = key
        first, count, growth = spec
        if type(plane) is not int or type(side) is not int or side not in (-1, 1) or not 0 <= plane + min(side, 0) < shape[2 - "xyz".index(axis)]:
            raise ValueError("Select an existing plane and an inward direction.")
        if not _positive(first) or type(count) is not int or not 1 <= count <= budget or not _positive(growth) or not 1 <= growth <= max_growth:
            raise ValueError("Invalid wall thickness, row count or growth.")
        reserved[axis] += count
        if reserved[axis] >= budget:
            raise ValueError("Wall layer count exceeds max_cells.")
        with np.errstate(over="ignore"):
            walls[key] = first * np.power(float(growth), np.arange(count))
    grids, owners, maximum, minimum = [], [], [], []
    ratio = 1.0
    for j, anchors in enumerate(axes):
        limits = sizes[..., j].min(axis=tuple(i for i in range(3) if i != 2 - j))
        grid, ids = _grade("xyz"[j], anchors, limits, walls, int(gap_intervals), float(max_growth), budget)
        widths = np.diff(grid)
        if len(widths) > 1:
            ratio = max(ratio, float(np.maximum(widths[1:] / widths[:-1], widths[:-1] / widths[1:]).max()))
        starts = np.searchsorted(grid, anchors[:-1])
        maximum.append(np.maximum.reduceat(widths, starts))
        minimum.append(np.minimum.reduceat(widths, starts))
        grids.append(grid)
        owners.append(ids)
        budget //= len(ids)

    def products(values):
        return np.stack(np.broadcast_arrays(values[0][None, None, :], values[1][None, :, None], values[2][:, None, None]), axis=-1)

    hi, lo = products(maximum), products(minimum)
    length = float(np.sqrt(np.linalg.eigvalsh(hi[..., :, None] * tensors * hi[..., None, :])[..., -1].max()))
    if not length <= 1 + 1e-10 or ratio > max_growth * (1 + 1e-10):
        raise ValueError("Actual spacing exceeded metric or growth limits. Check precision and layer settings.")
    det = lo.prod(axis=-1)
    if not np.all(np.isfinite(hi.prod(axis=-1))) or not np.all(np.isfinite(det) & (det > 256 * np.finfo(float).eps * hi.max(axis=-1) ** 3)):
        raise ValueError("Numerically unresolved block Jacobian. Review extreme aspect ratios.")
    base = mapped_mesh(x=grids[0], y=grids[1], z=grids[2], max_cells=max_cells)
    # One shared tensor lattice, then regroup connectivity by macroblock.
    ox, oy, oz = owners
    labels = ((oz[:, None, None] * shape[1] + oy[None, :, None]) * shape[2] + ox[None, None, :]).ravel()
    permutation = labels.argsort(kind="stable")
    cells = base.blocks[0].cells[permutation]
    intervals = base.blocks[0].intervals[permutation]
    offsets = np.r_[0, np.cumsum(np.bincount(labels))]
    blocks = tuple(Block("hex", cells[a:b], intervals[a:b]) for a, b in zip(offsets, offsets[1:]))
    mesh = HybridMesh(base.points, blocks, base.start, base.end)
    return MetricBlocks(mesh, tuple(grids), shape, length, ratio, float(det.min()), axes, tensors)


def recovered_metric(*, blocks: MetricBlocks, values, atol):
    """Tighten the metric using recovered axial curvature of a nodal field.

    Supply one scalar per original hex vertex. The target is an absolute
    interpolation tolerance in field units. The estimate assumes a smooth
    field inside each block. It is not a bound on solution error.
    """
    data = np.asarray(values)
    if not _positive(atol) or data.shape != (len(blocks.mesh.points),) or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
        raise ValueError("Provide a finite scalar per vertex and a positive absolute field tolerance.")
    u = data.astype(float).reshape(tuple(len(axis) for axis in blocks.axes[::-1]))
    result = blocks.metric.copy()
    indices = [np.searchsorted(grid, anchors) for grid, anchors in zip(blocks.axes, blocks.planes)]
    for position in np.ndindex(blocks.block_shape):
        spans = tuple(slice(axis[i], axis[i + 1] + 1) for i, axis in zip(position[::-1], indices))
        values = u[spans[::-1]]
        for j, (axis, part) in enumerate(zip(blocks.axes, spans)):
            z = axis[part]
            if len(z) < 3:
                raise ValueError("Curvature recovery requires at least two intervals per block direction.")
            slope = np.diff(np.moveaxis(values, 2 - j, -1), axis=-1) / np.diff(z)
            curvature = np.max(abs(2 * np.diff(slope, axis=-1) / (z[2:] - z[:-2])))
            # Linear interpolation contributes about h² |u''| / 8 in
            # each direction. Divide the error allowance among three axes.
            entry = position + (j, j)
            result[entry] = max(result[entry], 3 * curvature / (8 * atol))
    if not np.all(np.isfinite(result)):
        raise ValueError("Recovered metric overflow. Check field scaling and tolerance.")
    return result
