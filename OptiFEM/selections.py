"""Conservative remeshing support for named selections on linear spaces."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import numpy as np
from .mesh_checks import _facets


def _primitive(values):
    """Canonical rational direction, ignoring scale and sign."""
    first = next((v for v in values if v), None)
    if first is None:
        raise ValueError("Degenerate selection. Verify the mesh before binding.")
    return tuple(v / first for v in values)


def _support(points, facets):
    """Canonical planar patch boundaries, independent of subdivision.

    Interior edges on a plane cancel. On each support line, the endpoints
    left after pair cancellation describe the union of boundary intervals.
    Assumes a conforming mesh without overlaps.
    """
    exact = {i: tuple(Fraction(float(x)) for x in points[i]) for i in np.unique(facets)}

    def difference(a, b):
        return tuple(v - w for v, w in zip(a, b))

    groups = defaultdict(set)
    for ids in facets:
        vertices = [exact[i] for i in ids]
        plane = ()
        if len(ids) == 3:
            a, b, c = vertices
            x, y, z = difference(a, b)
            u, v, w = difference(a, c)
            n = _primitive((y * w - z * v, z * u - x * w, x * v - y * u))
            plane = (*n, sum(i * j for i, j in zip(n, a)))
        for a, b in combinations(vertices, 2):
            direction = _primitive(difference(a, b))
            k = next(i for i, v in enumerate(direction) if v)
            offset = tuple(v - a[k] * w for v, w in zip(a, direction))
            groups[plane, direction, offset].symmetric_difference_update((a[k], b[k]))
    profile = sorted((key, sorted(values)) for key, values in groups.items() if values)
    if not profile:
        raise ValueError("Empty selection. Review its physical support.")
    return sha256(repr(profile).encode("ascii")).hexdigest()


def _periodic_pairs(points, sides, axis):
    """Match translated boundary nodes, facet connectivity and material IDs."""
    nodes = []
    layouts = []
    for faces, labels in sides:
        ids = np.unique(faces)
        transverse = np.delete(points[ids], axis, axis=1)
        coords, order = np.unique(transverse, axis=0, return_index=True)
        if len(order) != len(ids):
            raise ValueError("Ambiguous periodic nodes. Check for duplicate coordinates.")
        rank = np.empty(len(points), dtype=np.int64)
        rank[ids[order]] = np.arange(len(ids))
        layout = np.column_stack((np.sort(rank[faces], axis=1), labels))
        layouts.append((coords, layout[np.lexsort(layout.T)]))
        nodes.append(ids[order])
    if any(not np.array_equal(a, b) for a, b in zip(*layouts)):
        raise ValueError("Periodic nodes, facets or materials differ. Match refinement on both sides.")
    return np.column_stack(nodes)


def _locate(space, kind, entities):
    if space.order != 1:
        raise ValueError("Use a linear mesh. Curved selections require CAD support.")
    points, cells = space.points, space.cells
    d = points.shape[1]
    if kind in ("boundary", "periodic") and len(entities) == (1 if kind == "boundary" else 2):
        # Track the adjacent material on each part of the selected plane.
        faces, order, starts, counts, _ = _facets(cells)
        outside = counts == 1
        owners = dict(zip(map(tuple, faces[outside]), space.cell_labels[order[starts[outside]] // (d + 1)]))
        supports = []
        sides = []
        for name in entities:
            ids = space.face_indices(name=name)
            if not len(ids):
                raise ValueError(f"Missing bounding face {name}. Review the selection.")
            facets = space.boundary_facets[ids]
            labels = np.array([owners[tuple(sorted(f))] for f in facets])
            supports.append(sorted((space.region_names[i], _support(points, facets[labels == i])) for i in np.unique(labels)))
            sides.append((facets, labels))
        if kind == "boundary":
            return ids, supports[0]
        if entities[0] == entities[1] or entities[0][0] != entities[1][0]:
            raise ValueError("Periodic sides must be opposite bounds of the same axis.")
        axis = "xyz".index(entities[0][0])
        return _periodic_pairs(points, sides, axis), supports
    elif kind in ("region", "interface") and len(entities) == (1 if kind == "region" else 2):
        if len(set(entities)) != len(entities) or any(space.region_names.count(name) != 1 for name in entities):
            raise ValueError("Missing or ambiguous material name. Review the selection.")
        materials = [space.region_names.index(name) for name in entities]
        if kind == "region":
            ids = np.flatnonzero(space.cell_labels == materials[0])
            if len(ids):
                faces, _, _, counts, _ = _facets(cells[ids])
                return ids, _support(points, faces[counts == 1])
        else:
            faces, _, _, counts, pairs = _facets(cells)
            keep = np.all(np.sort(space.cell_labels[pairs], axis=1) == sorted(materials), axis=1)
            facets = faces[counts == 2][keep]
            if len(facets):
                return facets, _support(points, facets)
    elif kind in ("edge", "vertex") and len(entities) == (d - 1 if kind == "edge" else d):
        if len({name[:1] for name in entities}) != len(entities):
            raise ValueError("Choose distinct bounding axes.")
        ids = np.arange(len(points))
        for name in entities:
            ids = np.intersect1d(ids, space.boundary_facets[space.face_indices(name=name)])
        if kind == "vertex" and len(ids) == 1:
            return ids, points[ids].tolist()
        if kind == "edge" and len(ids) > 1:
            edges = np.unique(np.sort(space.boundary_facets[:, list(combinations(range(d), 2))].reshape(-1, 2), axis=1), axis=0)
            edges = edges[np.isin(edges, ids).all(axis=1)]
            return edges, _support(points, edges)
    raise ValueError(f"Missing or ambiguous {kind} {entities}. Review the selection.")


@dataclass(frozen=True)
class Selection:
    """Named physical support with a serializable remeshing check."""

    name: str
    kind: str
    entities: tuple[str, ...]
    signature: str

    @classmethod
    def capture(cls, *, space, name, kind, entities):
        """Bind a named region, material pair, Cartesian boundary or translated periodic pair."""
        if not isinstance(name, str) or not name.strip() or isinstance(entities, str):
            raise ValueError("Supply a selection name and an ordered sequence of entity names.")
        entities = tuple(entities)
        _, support = _locate(space, kind, entities)
        return cls(name, kind, entities, repr((kind, entities, support)))

    def resolve(self, *, space):
        """Return current indices or connectivity only if physical support is unchanged."""
        ids, support = _locate(space, self.kind, self.entities)
        if repr((self.kind, tuple(self.entities), support)) != self.signature:
            raise ValueError(f"Selection {self.name!r} changed physical support. Review before reassigning.")
        return ids
