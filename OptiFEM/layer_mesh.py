"""Conforming, wall-normal grading for rectangular waveguide cross sections."""

from math import isfinite, log
from numbers import Integral, Real

import numpy as np

from . import _native
from .geometries import MultilayerWaveguide, RibWaveguide
from .space import FunctionSpace
from .waveguide import Waveguide, WaveguideMesh


def _axis(anchors, count, growth, layers):
    planes = np.unique(anchors)
    spans = np.diff(planes)
    if count < len(spans):
        raise ValueError(f"Need at least {len(spans)} intervals to retain all distinct planes on this axis.")
    # Apportion intervals by length, reserving at least one per feature.
    # A very short layer must survive even if its ideal count rounds to zero.
    ideal = count * (spans / spans.sum())
    counts = np.maximum(1, np.floor(ideal).astype(int))
    extra = count - int(counts.sum())
    if extra > 0:
        counts[np.argsort(counts - ideal, kind="stable")[:extra]] += 1
    while extra < 0:
        i = np.argmax(np.where(counts > 1, counts - ideal, -np.inf))
        counts[i] -= 1
        extra += 1

    coordinates = [planes[:1]]
    for start, stop, n in zip(planes[:-1], planes[1:], counts, strict=True):
        if growth == 1 or n <= 2:
            coordinates.append(np.linspace(start, stop, n + 1)[1:])
            continue
        # A common factor cancels when normalizing. Subtract the largest
        # exponent before taking exp and accumulate from each wall inward.
        i = np.arange(n)
        depth = np.minimum(np.minimum(i, n - 1 - i), layers)
        with np.errstate(under="ignore"):
            weights = np.exp(log(growth) * (depth - depth.max()))
        half = np.cumsum(weights[: n // 2]) / weights.sum() * (stop - start)
        right = half if n % 2 else half[:-1]  # Share the middle node for even n.
        coordinates.extend((start + half, stop - right[::-1], [stop]))
    grid = np.concatenate(coordinates)
    if not np.all(np.diff(grid) > 32 * np.finfo(float).eps * (planes[-1] - planes[0])):
        raise ValueError("Planes or graded rows are too close to resolve reliably. Reduce growth or separate the interfaces.")
    return grid


def layer_mesh(*, guide: Waveguide, shape: tuple[int, int], growth: float = 1.3, layers: int = 4, max_triangles: int = 2_000_000) -> WaveguideMesh:
    """Grade triangles toward horizontal walls and material interfaces.

    Parameters
    ----------
    guide : Waveguide
        Centred domain in metres. Only axis-aligned rectangular regions
        are supported. Later rectangles take precedence in overlaps.
    shape : pair of int
        Exact total x and y interval counts, including the graded rows.
    growth : float
        Ratio of successive row heights moving inward from each end of
        each y span. One gives uniform spacing within each span.
    layers : int
        Maximum growth steps per side. The two fronts meet in short spans.
    max_triangles : int
        Reject grids larger than this limit before allocating their nodes.

    Returns
    -------
    WaveguideMesh
        Linear triangles with labelled materials. Vertical interfaces
        partition the x grid without grading it.
    """
    if not isinstance(guide, Waveguide):
        raise TypeError("Provide a Waveguide.")
    if not isinstance(shape, (tuple, list, np.ndarray)) or np.ndim(shape) != 1 or len(shape) != 2:
        raise ValueError("Provide two interval counts in shape.")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (*shape, layers, max_triangles)):
        raise ValueError("Use positive integers for shape, layers and max_triangles.")
    if isinstance(growth, bool) or not isinstance(growth, Real) or not isfinite(growth) or growth < 1:
        raise ValueError("Choose finite growth >= 1.")
    nx, ny = map(int, shape)
    if 2 * nx * ny > max_triangles or (nx + 1) * (ny + 1) > np.iinfo(np.int32).max:
        raise ValueError(f"Requested {2 * nx * ny:,} triangles exceed the mesh budget or native index range.")

    half = np.asarray(guide.size) / 2
    bounds = [-half, half]
    # Waveguide.add_rectangle stores its two opposite corners. Reject
    # polygons and curved shapes instead of using their bounding boxes.
    for name, (_, corners, _) in guide._regions.items():
        if len(corners) != 2:
            raise ValueError(f"Region {name} is not an axis-aligned rectangle.")
        low, high = np.clip(corners, -half, half)
        # Built-in continuous films store only two y anchors at x = 0.
        stack_film = isinstance(guide, MultilayerWaveguide) and name.startswith("layer_") and low[0] == high[0] == 0
        if stack_film or (isinstance(guide, RibWaveguide) and name == "slab"):
            low[0], high[0] = -half[0], half[0]
        if isinstance(guide, RibWaveguide) and name == "rib":
            # Evaluate the shared plane once, avoiding a roundoff-sized gap.
            _, slab, _ = guide._regions["slab"]
            low[1] = np.clip(slab[-1][1], -half[1], half[1])
        if not np.all(high > low):
            raise ValueError(f"Region {name} has no resolved area inside the guide.")
        bounds.extend((low, high))
    x_planes, y_planes = np.asarray(bounds).T
    x = _axis(x_planes, nx, 1, 0)
    y = _axis(y_planes, ny, growth, min(int(layers), ny))
    # Assign whole strips by their exact interface indices, avoiding
    # centroid classification of very thin rectangles.
    owners = np.zeros((ny, nx), dtype=np.int32)
    for label in range(1, len(guide._regions) + 1):
        low, high = bounds[2 * label : 2 * label + 2]
        left, right = np.searchsorted(x, [low[0], high[0]])
        bottom, top = np.searchsorted(y, [low[1], high[1]])
        owners[bottom:top, left:right] = label
    names = ("background", *guide._regions)
    for label in np.flatnonzero(np.bincount(owners.ravel(), minlength=len(names))[1:] == 0) + 1:
        raise ValueError(f"Region {names[label]} is completely covered. Check rectangle ordering and overlap.")

    points = np.column_stack((np.tile(x, ny + 1), np.repeat(y, nx + 1)))
    first = np.arange(len(points)).reshape(ny + 1, nx + 1)[:-1, :-1].reshape(-1, 1)
    cells = np.vstack((first + [0, 1, nx + 2], first + [0, nx + 2, nx + 1]))
    space = FunctionSpace._from_native(space=_native.Space(points, cells, np.tile(owners.ravel(), 2), names))
    models = (guide.background, *(region[0] for region in guide._regions.values()))
    return WaveguideMesh(space=space, labels=space.cell_labels, names=names, models=models)
