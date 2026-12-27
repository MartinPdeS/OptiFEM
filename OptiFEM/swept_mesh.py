"""Constrained straight sweeps with material and section data transfer."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from . import _native
from .mesh_checks import validate_mesh
from .space import FunctionSpace


@dataclass(frozen=True)
class Sweep:
    """Cell maps index section triangles and axial intervals respectively."""

    space: FunctionSpace
    triangles: np.ndarray
    intervals: np.ndarray


def sweep_section(*, section, planes, max_cells=2_000_000, intersections=False):
    """Sweep conforming linear triangles along strictly increasing z planes in metres.

    The section must be free of overlaps. Set intersections=True for exact
    section intersection checks. Three tetrahedra fill each prism. Vertex
    numbers are plane-major. All exterior and material edges are swept.
    """
    z = np.asarray(planes)
    if z.ndim != 1 or len(z) < 2 or z.dtype.kind not in "iuf":
        raise ValueError("Expected at least two real axial planes.")
    z = z.astype(float)
    if not np.isfinite(z).all() or not np.all(np.diff(z) > 0):
        raise ValueError("Expected finite strictly increasing planes.")
    x, c = section.points, section.cells
    if x.shape[1] != 2 or c.shape[1] != 3:
        raise ValueError("Expected a linear triangular section.")
    total = 3 * len(c) * (len(z) - 1)
    if isinstance(max_cells, bool) or not isinstance(max_cells, Integral) or total > max_cells or max(total * 4, len(z) * len(x)) > np.iinfo(np.int32).max:
        raise ValueError(f"Sweep needs {total} tetrahedra. Check max_cells and index range.")
    report = validate_mesh(points=x, cells=c, intersections=intersections)
    points = np.column_stack((np.tile(x, (len(z), 1)), np.repeat(z, len(x))))
    # The smaller endpoint always connects to the larger endpoint above.
    # This fixes shared diagonals even across reversed input triangles.
    nodes = np.sort(c, axis=1)
    template = np.stack([np.column_stack((nodes[:, : j + 1], nodes[:, j:] + len(x))) for j in range(3)], axis=1)
    cells = np.empty((total, 4), dtype=np.int64)
    for i, block in enumerate(cells.reshape(len(z) - 1, -1, 4)):
        block[:] = template.reshape(-1, 4) + i * len(x)
    for start in range(0, total, 8192):
        chunk = cells[start : start + 8192]
        v = points[chunk]
        flip = np.linalg.det(v[:, 1:] - v[:, :1]) < 0
        chunk[flip, :2] = chunk[flip, 1::-1]
    triangles = np.tile(np.repeat(np.arange(len(c)), 3), len(z) - 1)
    intervals = np.repeat(np.arange(len(z) - 1), 3 * len(c))
    labels = section.cell_labels[triangles]
    space = FunctionSpace._from_native(space=_native.Space(points, cells, labels, section.region_names))
    expected = report["measure"] * (z[-1] - z[0])
    if not np.isfinite(expected) or expected <= 0 or not np.isclose(space.measures.sum(), expected, rtol=1e-10, atol=0):
        raise ValueError("Unresolved sweep volume.")
    return Sweep(space, triangles, intervals)
