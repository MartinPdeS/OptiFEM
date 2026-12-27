"""Conforming multi-material hexahedra for verified orthogonal CAD boxes."""

from dataclasses import dataclass
from itertools import product
from math import prod
from numbers import Integral

import numpy as np

from .cad_import import _snapshot
from .metric_blocks import MetricBlocks, metric_blocks


@dataclass(frozen=True)
class BoxAssembly:
    """Material assignment in the block order of the fitted sweep."""

    fit: MetricBlocks
    materials: tuple[str, ...]
    volumes_m3: dict[str, float]
    contacts_m2: dict[tuple[str, str], float]

    def cell_values(self, values):
        """Expand one scalar per named region in solver cell order."""
        if set(values) != set(self.materials):
            raise ValueError("Provide one scalar per region.")
        data = np.asarray([values[n] for n in self.materials])
        if data.ndim != 1 or data.dtype.kind not in "iuf" or not np.isfinite(data).all():
            raise ValueError("Use finite real material values.")
        return np.repeat(data, [len(b.cells) for b in self.fit.mesh.blocks])


def _box(cad, part):
    faces = part["faces"]
    if len(faces) != 6 or any(f["kind"] != "Plane" or f["edge_count"] != 4 for f in faces):
        raise ValueError("Only unpartitioned axis-aligned boxes can be swept.")
    edges = set(cad.model.getBoundary([(2, f["tag"]) for f in faces], combined=False, oriented=False))
    if len(edges) != 12 or any(cad.model.getType(d, t) != "Line" for d, t in edges):
        raise ValueError("Expected twelve straight edges.")
    vertices = set(cad.model.getBoundary(sorted(edges), combined=False, oriented=False))
    points = np.array([cad.model.getValue(d, t, []) for d, t in vertices]) * cad.unit
    lo, hi = points.min(axis=0), points.max(axis=0)
    corners = set(product(*zip(lo, hi, strict=True)))
    if len(vertices) != 8 or len(corners) != 8 or set(map(tuple, points)) != corners:
        raise ValueError("Rotated or ambiguous box corners. Use a fitted tetrahedral mesh.")
    if not np.isclose(np.prod(hi - lo), part["volume_m3"], rtol=1e-9, atol=0):
        raise ValueError("Box volume differs from CAD.")
    return lo, hi


def sweep_boxes(*, cad, parts, metric, contacts=(), fill=None, layers=None, gap_intervals=2, max_growth=1.5, max_cells=500000):
    """Sweep verified boxes along z. Only explicit fill permits uncovered space.

    All region tags must be assigned. For a nonrectangular union, fill
    covers every unassigned block of the bounding box. Declare each direct
    part-to-part face contact. Fill is bonded to every adjoining face.
    """
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i < 1 for i in (max_cells, gap_intervals)):
        raise ValueError("Use positive integer cell and interval limits.")
    records = {p["tag"]: p for p in _snapshot(cad)}
    names = list(parts)
    if not parts or any(not isinstance(n, str) or not n.strip() for n in names) or set(parts.values()) != records.keys() or len(parts) != len(records):
        raise ValueError("Assign each solid exactly once.")
    if fill is not None and (not isinstance(fill, str) or not fill.strip() or fill in parts):
        raise ValueError("Use a distinct fill region.")
    expected = set()
    for pair in contacts:
        if isinstance(pair, str) or len(pair) != 2 or len(set(pair)) != 2 or not set(pair) <= parts.keys():
            raise ValueError("Declare contacts between distinct named solids.")
        expected.add(tuple(sorted(pair)))
    bounds = np.array([_box(cad, records[parts[n]]) for n in names])
    planes = [np.unique(bounds[:, :, j]) for j in range(3)]
    shape = tuple(len(p) - 1 for p in planes[::-1])
    if prod(shape) * int(gap_intervals) ** 3 > max_cells:
        raise ValueError("Plane partition exceeds max_cells.")
    owners = np.full(shape, -1, dtype=int)
    for i, box in enumerate(bounds):
        sub = tuple(slice(*np.searchsorted(p, box[:, j])) for j, p in reversed(list(enumerate(planes))))
        if np.any(owners[sub] != -1):
            raise ValueError("Overlapping block interiors.")
        owners[sub] = i
    if np.any(owners < 0):
        if fill is None:
            raise ValueError("Unassigned gap. Model the entire envelope or explicitly choose fill.")
        owners[owners < 0] = len(names)
        names.append(fill)
    widths = list(map(np.diff, planes[::-1]))
    areas = {}
    for axis in range(3):
        left, right = np.moveaxis(owners, axis, 0)[:-1], np.moveaxis(owners, axis, 0)[1:]
        face = np.outer(*(w for j, w in enumerate(widths) if j != axis))
        for k, i, j in zip(*np.nonzero(left != right), strict=True):
            pair = tuple(sorted((names[left[k, i, j]], names[right[k, i, j]])))
            areas[pair] = areas.get(pair, 0.0) + float(face[i, j])
    if {pair for pair in areas if fill not in pair} != expected:
        raise ValueError("Declared contacts differ from the actual shared faces.")
    fit = metric_blocks(x=planes[0], y=planes[1], z=planes[2], metric=metric, layers=layers, gap_intervals=gap_intervals, max_growth=max_growth, max_cells=max_cells)
    materials = tuple(names[i] for i in owners.ravel())
    volumes = dict.fromkeys(names, 0.0)
    for n, b in zip(materials, fit.mesh.blocks, strict=True):
        xyz = fit.mesh.points[b.cells]
        volumes[n] += float(np.prod(np.ptp(xyz, axis=1), axis=1).sum())
    for name, tag in parts.items():
        if not np.isclose(volumes[name], records[tag]["volume_m3"], rtol=1e-9, atol=0):
            raise ValueError(f"Sweep changed the volume of {name}.")
    return BoxAssembly(fit, materials, volumes, areas)
