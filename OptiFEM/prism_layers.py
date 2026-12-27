"""Checked normal extrusion of conforming triangular patches into prism stacks."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np

from .hybrid import Block, HybridMesh
from .mesh_checks import _conflict, _unresolved_pairs, validate_surface
from .predicates import _cross, _dot, _integers, _normal, _sub


@dataclass(frozen=True)
class PrismLayers:
    """Prisms are ordered by layer then source face. Lengths are in metres."""

    mesh: HybridMesh
    offsets: np.ndarray
    parent_faces: np.ndarray
    directions: np.ndarray
    min_jacobian: float
    min_normal_spacing: float


def _topology(points, faces):
    if len(np.unique(points, axis=0)) < len(points) or len(np.unique(faces)) != len(points):
        raise ValueError("Provide unique coordinates and remove unused nodes.")
    ordered = np.sort(faces, axis=1)
    if np.any(np.diff(ordered, axis=1) == 0) or len(np.unique(ordered, axis=0)) != len(faces):
        raise ValueError("Repeated vertex or duplicate surface triangle.")
    edges = defaultdict(list)
    rings = defaultdict(set)
    for i, face in enumerate(faces):
        for a, b in zip(face, face[[1, 2, 0]]):
            edges[min(a, b), max(a, b)].append((i, a < b))
            rings[a].add(i)
    neighbors = defaultdict(set)
    open_patch = False
    for edge, owners in edges.items():
        if len(owners) == 1:
            open_patch = True
            continue
        if len(owners) > 2:
            raise ValueError(f"Non-manifold edge {edge}.")
        (i, left), (j, right) = owners
        if left == right:
            raise ValueError(f"Inconsistent face orientation at edge {edge}.")
        neighbors[i].add(j)
        neighbors[j].add(i)
    for node, ring in rings.items():
        queue = [ring.pop()]
        while queue:
            reached = neighbors[queue.pop()] & ring
            ring.difference_update(reached)
            queue.extend(reached)
        if ring:
            raise ValueError(f"Disconnected surface fan at node {node}.")
    if not open_patch:
        report = validate_surface(triangles=points[faces])
        if report["reversed_shell_seeds"]:
            raise ValueError("Correct the shell orientation before choosing an extrusion side.")


def _directions(points, faces):
    vertices = points[faces]
    edges = np.roll(vertices, -1, axis=1) - vertices
    normals = np.cross(edges[:, 0], -edges[:, 2])
    lengths = np.linalg.norm(normals, axis=1)
    if not np.all(np.isfinite(lengths) & (lengths > 256 * np.finfo(float).eps * np.max(abs(edges), axis=(1, 2)) ** 2)):
        raise ValueError("Degenerate or numerically unresolved surface triangle.")
    normals /= lengths[:, None]
    # Corner angles avoid weighting a wall more strongly simply because
    # its triangles are larger. Every incident face shares one column.
    directions = np.zeros_like(points)
    for i in range(3):
        angles = np.arctan2(lengths, -np.einsum("ij,ij->i", edges[:, i], edges[:, i - 1]))
        np.add.at(directions, faces[:, i], normals * angles[:, None])
    norm = np.linalg.norm(directions, axis=1)
    if not np.all(norm > 256 * np.finfo(float).eps):
        raise ValueError("Opposed normals cancel. Split the patch at the sharp corner.")
    directions /= norm[:, None]
    if np.any(np.einsum("ijk,ik->ij", directions[faces], normals) <= 0):
        raise ValueError("A column points behind a neighboring face. Split the concave corner.")
    return directions, normals


def _certificate(lower, upper, opposite=None):
    # Derivative columns are convex combinations of edge vectors. A
    # multilinear determinant attains its minimum over their product at
    # extreme vectors. All operations here use exact binary64-scaled ints.
    along = [_sub(t[1], t[0]) for t in (lower, upper)]
    across = [_sub(t[2], t[0]) for t in (lower, upper)]
    height = [_sub(q, p) for p, q in zip(lower, upper)]
    if opposite is not None:
        # Parameterize the second prism on the reflected reference
        # triangle. The two maps agree on their shared bilinear face.
        across.extend((_sub(lower[0], opposite[0]), _sub(upper[0], opposite[1])))
        height.append(_sub(opposite[1], opposite[0]))
    normals = [_cross(a, b) for a in along for b in across]
    return min(_dot(n, h) for n in normals for h in height)


def _collisions(points, prisms, obstacles, stride):
    cloud = np.vstack((points, obstacles.reshape(-1, 3)))
    exact = _integers(cloud.tolist())
    minimum = None
    for i, ids in enumerate(prisms):
        vertices = [exact[node] for node in ids]
        det = _certificate(vertices[:3], vertices[3:])
        scale = max(max(row) - min(row) for row in zip(*vertices))
        if det * 2**42 <= scale**3:
            raise ValueError(f"Unresolved or folded prism {i}. Reduce stack thickness or split the corner.")
        minimum = det if minimum is None else min(minimum, det)

    # Pad the obstacle IDs to reuse the existing broad phase. Exact
    # separation below operates on unique corners, never the padding.
    ids = np.arange(len(points), len(cloud)).reshape(-1, 3)
    for index, row in enumerate(ids):
        try:
            _normal([exact[v] for v in row])
        except ValueError as error:
            raise ValueError(f"Degenerate obstacle triangle {index}.") from error
    cells = np.vstack((prisms, np.tile(ids, (1, 2))))
    for i, j in _unresolved_pairs(cloud[cells], cells, exact):
        i, j = sorted((i, j))
        if i >= len(prisms):
            continue
        a, b = set(cells[i]), set(cells[j])
        shared = a & b
        if len(shared) == 4:
            # Neighboring wedges generally have overlapping convex hulls
            # around a warped side. Prove injectivity on their common
            # reference domain using a bound on every average derivative.
            order = cells[i, :3]
            k = next(k for k, node in enumerate(order) if node not in shared)
            base = np.roll(order, -k - 1)
            other = next(node for node in cells[j, :3] if node not in shared)
            bound = _certificate([exact[v] for v in base], [exact[v + stride] for v in base], (exact[other], exact[other + stride]))
            if bound <= 0:
                raise ValueError(f"Uncertified corner at prisms {i}, {j}. Reduce thickness or split the feature.")
        elif _conflict(a, b, exact):
            target = f"prism {j}" if j < len(prisms) else f"obstacle triangle {j - len(prisms)}"
            raise ValueError(f"Collision or unresolved clearance between prism {i} and {target}. Reduce stack thickness or separate the surfaces.")
    denominator = max(float(x).as_integer_ratio()[1] for x in cloud.flat)
    lower = float(np.nextafter(minimum / denominator**3, 0))
    if not isfinite(lower) or lower <= 0:
        raise ValueError("Prism Jacobian outside floating-point range.")
    return lower


def prism_layers(*, points, triangles, first, count, growth=1.2, side="positive", obstacles=None, max_cells=100000) -> PrismLayers:
    """Extrude a manifold triangle patch along angle-weighted unit normals.

    First thickness is column length in metres. The positive side follows
    the winding. Obstacle triangles (N,3,3) must stay strictly separated.
    Collisions fail the whole request. No rows or input points are removed.
    """
    x, faces = np.asarray(points), np.asarray(triangles)
    if x.ndim != 2 or x.shape[1] != 3 or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Expected finite 3D coordinates in metres.")
    if faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu" or faces.min() < 0 or faces.max() >= len(x):
        raise ValueError("Expected valid triangular connectivity.")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (count, max_cells)) or any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in (first, growth)) or first <= 0 or growth < 1 or side not in ("positive", "negative"):
        raise ValueError("Use positive first, count and max_cells, growth >= 1 and positive or negative side.")
    count = int(count)
    if count * len(faces) > min(max_cells, 2**31 // 36) or (count + 1) * len(x) >= 2**31:
        raise ValueError("Prism count exceeds max_cells or the native index range.")
    barriers = np.empty((0, 3, 3)) if obstacles is None else np.asarray(obstacles)
    if barriers.ndim != 3 or barriers.shape[1:] != (3, 3) or barriers.dtype.kind not in "iuf" or not np.isfinite(barriers).all():
        raise ValueError("Expected finite obstacle triangles with shape (N,3,3).")
    x = x.astype(float)
    faces = faces.astype(np.int64)
    _topology(x, faces)
    if side == "negative":
        faces = faces[:, [0, 2, 1]]
    directions, normals = _directions(x, faces)
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = np.r_[0, np.cumsum(first * np.power(float(growth), np.arange(count)))]
        stations = x + offsets[:, None, None] * directions
    if not np.isfinite(stations).all() or not np.all(np.diff(offsets) > 0):
        raise ValueError("Unresolved layer spacing. Check first, count and growth.")
    intervals = np.repeat(np.arange(count), len(faces))
    parents = np.tile(np.arange(len(faces)), count)
    bottom = faces[parents] + len(x) * intervals[:, None]
    prisms = np.column_stack((bottom, bottom + len(x)))
    cloud = stations.reshape(-1, 3)
    lower = _collisions(cloud, prisms, barriers.astype(float), len(x))
    origin = np.arange(len(x))
    mesh = HybridMesh(cloud, (Block("prism", prisms, intervals),), origin, origin + count * len(x))
    spacing = np.einsum("ijk,ik->ij", (stations[1] - x)[faces], normals)
    if not np.all(spacing > 0):
        raise ValueError("First layer has no resolved normal thickness.")
    for data in (cloud, prisms, intervals, mesh.start, mesh.end, offsets, parents, directions):
        data.flags.writeable = False
    return PrismLayers(mesh, offsets, parents, directions, lower, float(spacing.min()))
