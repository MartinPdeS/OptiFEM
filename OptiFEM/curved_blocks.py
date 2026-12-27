"""Certified trilinear hex sweeps along sampled space curves."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .hybrid import Block, HybridMesh
from .metric_blocks import MetricBlocks


@dataclass(frozen=True)
class CurvedBlocks:
    """Frames contain transverse x, transverse y and tangent as rows."""

    mesh: HybridMesh
    frames: np.ndarray
    min_jacobian: float


def _real(data, shape, name):
    values = np.asarray(data)
    if values.dtype.kind not in "iuf" or values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Expected finite real {name} with shape {shape}.")
    return values.astype(float)


def _unit(vectors):
    norm = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("Repeated center, zero tangent or unresolved frame direction.")
    return vectors / norm


def _frames(centers, tangents, initial_axis, twist):
    edges = _unit(np.diff(centers, axis=0))
    if tangents is None:
        tangents = np.vstack((edges[0], _unit(edges[:-1] + edges[1:]), edges[-1]))
    else:
        tangents = _unit(_real(tangents, centers.shape, "tangents"))
    if np.any((tangents[:-1] * edges).sum(axis=1) <= 0) or np.any((tangents[1:] * edges).sum(axis=1) <= 0):
        raise ValueError("Orient each station tangent along both adjacent path segments.")
    initial = _unit(_real(initial_axis, (3,), "initial axis"))
    first = initial - (initial @ tangents[0]) * tangents[0]
    if np.linalg.norm(first) < 1e-8:
        raise ValueError("Choose initial_axis transverse to the first tangent.")
    axes = [_unit(first)]
    for a, b in zip(tangents, tangents[1:]):
        # Minimal rotation taking a to b, acting on a transverse vector.
        denominator = 1 + a @ b
        if denominator < 1e-8:
            raise ValueError("Near reversal of the tangent. Add intermediate stations.")
        direction = axes[-1] - (axes[-1] @ b) / denominator * (a + b)
        axes.append(_unit(direction - (direction @ b) * b))
    angle = _real(twist, () if np.ndim(twist) == 0 else (len(centers),), "twist").reshape(-1, 1)
    transverse = np.cos(angle) * axes + np.sin(angle) * np.cross(tangents, axes)
    return np.stack((transverse, np.cross(tangents, transverse), tangents), axis=1)


def _down(value):
    return np.nextafter(value, -np.inf)


def _up(value):
    return np.nextafter(value, np.inf)


def _multiply(a, b):
    products = [x * y for x in a for y in b]
    return _down(np.minimum.reduce(products)), _up(np.maximum.reduce(products))


def _determinant(lower, upper):
    # Bound the determinant of *every* matrix in the componentwise
    # derivative enclosure. No assumptions about the location of extrema.
    lo = 0.0
    for i in range(3):
        for sign in (1, -1):
            term = lower[:, 0, i], upper[:, 0, i]
            for j in (1, 2):
                k = (i + sign * j) % 3
                term = _multiply(term, (lower[:, j, k], upper[:, j, k]))
            if sign == 1:
                lo = _down(lo + term[0])
            else:
                lo = _down(lo - term[1])
    return lo


def _certify(points, axes):
    # A trilinear map's derivative along an axis is a convex combination
    # of its four edge differences. Normalize by positive common lattice
    # widths so a single reference space spans all cells continuously.
    lower, upper = [], []
    minimum, maximum = 1.0, 1.0
    for i, axis in enumerate(axes):
        widths = np.diff(axis)
        if not np.all(np.isfinite(widths) & (widths > 0)):
            raise ValueError("Expected finite increasing source coordinates.")
        minimum = _down(minimum * widths.min())
        maximum = _up(maximum * widths.max())
        divisor = widths.reshape([len(widths) if j == 2 - i else 1 for j in range(4)])
        delta = np.diff(points, axis=2 - i)
        lo = _down(_down(delta) / divisor).min(axis=(1, 2))
        hi = _up(_up(delta) / divisor).max(axis=(1, 2))
        if i < 2:
            lo, hi = np.minimum(lo[:-1], lo[1:]), np.maximum(hi[:-1], hi[1:])
        lower.append(lo)
        upper.append(hi)
    lower = np.stack(lower, axis=1)
    upper = np.stack(upper, axis=1)
    if len(lower) > 1:
        # A segment inside two adjacent slabs has an average derivative
        # inside their combined enclosure. A positive determinant there
        # excludes coincident images of distinct points in the pair.
        lower = np.minimum(lower[:-1], lower[1:])
        upper = np.maximum(upper[:-1], upper[1:])
    if not 0 < minimum <= maximum < np.inf:
        raise ValueError("Reference widths exceed the Jacobian calculation range.")
    bound = _down(_determinant(lower, upper) * minimum)
    scale = np.maximum(abs(lower), abs(upper)).max(axis=(1, 2))
    if not np.all(np.isfinite(bound) & (bound > 256 * np.finfo(float).eps * scale**3 * maximum)):
        raise ValueError("Cannot certify positive Jacobian throughout adjoining slabs. Reduce curvature, twist or section size, or add stations.")
    return float(bound.min())


def _separate(points, centers):
    # For each intervening slab, choose a separating plane halfway
    # along its chord. First test station boxes, then only project the
    # actual grid nodes of boxes that straddle the plane. All trilinear
    # images lie in the convex hull of these nodes.
    lower = points.min(axis=(1, 2))
    upper = points.max(axis=(1, 2))
    for j in range(1, len(centers) - 2):
        direction = centers[j + 1] - centers[j]
        origin = centers[j] + direction / 2

        def projection(left, right, direction=direction, origin=origin):
            lo, hi = _multiply((_down(left - origin), _up(right - origin)), (direction,))
            return _down(_down(lo[..., 0] + lo[..., 1]) + lo[..., 2]), _up(_up(hi[..., 0] + hi[..., 1]) + hi[..., 2])

        minimum, maximum = projection(lower, upper)
        near = np.flatnonzero(np.where(np.arange(len(points)) <= j, ~(maximum < 0), ~(minimum > 0)))
        if near.size:
            vertices = points[near]
            lo, hi = projection(vertices, vertices)
            if not np.all(hi[near <= j] < 0) or not np.all(lo[near > j] > 0):
                raise ValueError(f"Remote slab separation unresolved across interval {j}. Check path overlap and section clearance.")


def sweep_blocks(*, blocks: MetricBlocks, centers, tangents=None, initial_axis=(1, 0, 0), twist=0.0, scale=1.0, max_stations=4096) -> CurvedBlocks:
    """Map all Cartesian blocks onto common transverse station planes.

    Provide one center in metres per refined z coordinate. Optional tangents
    set the station normals. Twist in radians and positive isotropic scale
    may be scalar or one value per station. The cross-section midpoint
    follows the path. Sections and cells share the original topology.
    """
    if not isinstance(blocks, MetricBlocks):
        raise TypeError("Pass the complete output of metric_blocks.")
    x, y, z = blocks.axes
    n = len(z)
    if not isinstance(max_stations, Integral) or isinstance(max_stations, bool) or not 2 <= n <= max_stations:
        raise ValueError("Station count outside max_stations. Check the centerline and budget.")
    centers = _real(centers, (n, 3), "centers")
    factors = _real(scale, () if np.ndim(scale) == 0 else (n,), "scale").reshape(-1, 1, 1, 1)
    if np.any(factors <= 0):
        raise ValueError("Choose strictly positive section scales.")
    frames = _frames(centers, tangents, initial_axis, twist)
    dx = (x - x[0]) - (x[-1] - x[0]) / 2
    dy = (y - y[0]) - (y[-1] - y[0]) / 2
    offset = dx[None, None, :, None] * frames[:, None, None, 0] + dy[None, :, None, None] * frames[:, None, None, 1]
    points = centers[:, None, None, :] + factors * offset
    source = blocks.mesh
    size = len(x) * len(y)
    if not np.isfinite(points).all() or source.points.shape != (n * size, 3):
        raise ValueError("Invalid source lattice or mapped coordinates.")
    # Verify the exact connectivity assumed by the certificate, including
    # ownership across block boundaries. Detach from mutable source arrays.
    stride = np.array([0, 1, len(x) + 1, len(x)])
    pattern = np.r_[stride, stride + size]
    origins = []
    copies = []
    for block in source.blocks:
        cells = block.cells
        if block.kind != "hex" or cells.shape[1] != 8 or not np.array_equal(cells, cells[:, :1] + pattern):
            raise ValueError("Modified or unsupported source connectivity.")
        origins.append(cells[:, 0])
        copy = Block(block.kind, cells.copy(), block.intervals.copy())
        copy.cells.flags.writeable = copy.intervals.flags.writeable = False
        copies.append(copy)
    expected = np.arange(n * size).reshape(n, len(y), len(x))[:-1, :-1, :-1].ravel()
    if not np.array_equal(np.sort(np.concatenate(origins)), expected):
        raise ValueError("Missing or repeated source cells.")
    bound = _certify(points, blocks.axes)
    _separate(points, centers)
    start = np.arange(size)
    mesh = HybridMesh(points.reshape(-1, 3), tuple(copies), start, start + size * (n - 1))
    mesh.points.flags.writeable = mesh.start.flags.writeable = mesh.end.flags.writeable = False
    frames.flags.writeable = False
    return CurvedBlocks(mesh, frames, bound)
