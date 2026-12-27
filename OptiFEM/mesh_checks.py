"""Independent checks for linear triangles and tetrahedra in SI units."""

from collections import defaultdict
from itertools import combinations
from .predicates import _integers, _normal, _dot, _sub, classify_solid, triangles_intersect
import numpy as np


def _arrays(points, cells):
    x, c = np.asarray(points), np.asarray(cells)
    if x.ndim != 2 or x.shape[1] not in (2, 3) or x.dtype.kind not in "iuf" or not np.isfinite(x).all():
        raise ValueError("Supply finite real 2D or 3D coordinates in metres.")
    if c.ndim != 2 or not len(c) or c.shape[1] != x.shape[1] + 1 or c.dtype.kind not in "iu" or c.min() < 0 or c.max() >= len(x):
        raise ValueError("Supply nonempty linear simplex connectivity with valid node indices.")
    return np.asarray(x, dtype=float), np.asarray(c, dtype=np.int64)


def _facets(c):
    """Return canonical facets, owners, multiplicities and interior pairs."""
    width = c.shape[1]
    local = np.array(list(combinations(range(width), width - 1)))
    faces = np.sort(c[:, local].reshape(-1, width - 1), axis=1)
    order = np.lexsort(faces.T)
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(faces[order], axis=0), axis=1)) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    pairs = starts[counts == 2]
    return faces[order[starts]], order, starts, counts, np.column_stack((order[pairs], order[pairs + 1])) // width


def quality_metrics(*, points, cells, batch=8192):
    """Return per-cell linear quality arrays, angles in degrees and signed SI measures.

    Shape metrics are independent of winding. See the mesh verification guide
    for normalizations. Singular cells cannot be assigned finite shape metrics.
    """
    x, c = _arrays(points, cells)
    if type(batch) is not int or batch < 1:
        raise ValueError("Use a positive integer batch size.")
    d = x.shape[1]
    pairs = list(combinations(range(d + 1), 2))
    i, j = np.array(pairs).T
    # Unit regular simplex with edge dot products 1/2 at vertex zero.
    reference = np.linalg.cholesky((np.eye(d) + 1) / 2)
    result = {}
    for start in range(0, len(c), batch):
        sl = slice(start, start + batch)
        vertices = x[c[sl]]
        edges = vertices[:, 1:] - vertices[:, :1]
        lengths = np.linalg.norm(vertices[:, i] - vertices[:, j], axis=2)
        scale = lengths.max(axis=1)
        if np.any(scale == 0):
            raise ValueError("Collapsed cell in quality calculation.")
        edges /= scale[:, None, None]
        lengths /= scale[:, None]
        det = np.linalg.det(edges)
        bad = np.flatnonzero(~np.isfinite(det) | (abs(det) <= 64 * np.finfo(float).eps))
        if len(bad):
            raise ValueError(f"Unresolved Jacobian at cell {start + bad[0]}.")
        weighted = np.linalg.solve(reference, edges)
        singular = np.linalg.svd(weighted, compute_uv=False)
        # Gradients of the barycentric basis are inward facet normals.
        grads = np.linalg.inv(edges).transpose(0, 2, 1)
        grads = np.concatenate((-grads.sum(axis=1, keepdims=True), grads), axis=1)
        norms = np.linalg.norm(grads, axis=2)
        normals = grads / norms[:, :, None]
        angles = np.degrees(np.arccos(np.clip(-np.sum(normals[:, i] * normals[:, j], axis=2), -1, 1)))
        center = np.linalg.solve(edges, (np.sum(edges**2, axis=2) / 2)[..., None])[..., 0]
        circumradius = np.linalg.norm(center, axis=1)
        products = np.stack([lengths[:, (i == k) | (j == k)].prod(axis=1) for k in range(d + 1)], axis=1)
        jac = det * scale**d
        ideal = np.degrees(np.arccos(1 / d))
        low, high = angles.min(axis=1), angles.max(axis=1)
        kind = "angle" if d == 2 else "dihedral"
        values = {
            "jacobian": jac,
            "signed_measure": jac / (2 if d == 2 else 6),
            "scaled_jacobian": abs(det) / products.max(axis=1),
            "mean_ratio": d * singular.prod(axis=1) ** (2 / d) / np.sum(singular**2, axis=1),
            "condition": singular[:, 0] / singular[:, -1],
            "aspect_ratio": 1 / lengths.min(axis=1),
            "radius_ratio": d / (norms.sum(axis=1) * circumradius),
            f"min_{kind}_deg": low,
            f"max_{kind}_deg": high,
            "skewness": np.maximum((ideal - low) / ideal, (high - ideal) / (180 - ideal)),
        }
        for name, value in values.items():
            if start == 0:
                result[name] = np.empty(len(c))
            result[name][sl] = value
    *_, adjacent = _facets(c)
    h = abs(result["signed_measure"]) ** (1 / d)
    a, b = adjacent.T
    ratios = np.ones(len(c))
    np.maximum.at(ratios, a, h[a] / h[b])
    np.maximum.at(ratios, b, h[b] / h[a])
    result["neighbor_size_ratio"] = ratios
    return result


def _candidates(low, high):
    """Sweep on the axis with greatest extent relative to mean element width."""
    axis = np.argmax((high.max(axis=0) - low.min(axis=0)) / (high - low).mean(axis=0))
    order = np.argsort(low[:, axis], kind="stable")
    starts = low[order, axis]
    for k, i in enumerate(order):
        stop = np.searchsorted(starts, high[i, axis], side="right")
        other = order[k + 1 : stop]
        hits = ((high[other] >= low[i]) & (low[other] <= high[i])).all(axis=1)
        for j in other[hits]:
            yield int(i), int(j)


def _unresolved_pairs(vertices, cells, exact):
    """Prune broad-phase pairs with exact coordinate and diagonal projections.

    A touching support plane restricts any intersection to the convex hull
    of vertices on the plane. Intersect these vertex masks across planes.
    If either hull uses only shared vertices, no extra contact is possible.
    """
    from itertools import islice

    d = vertices.shape[2]
    # Ranks preserve exact order and ties while keeping the pair table numeric.
    columns = list(zip(*exact))
    for i, j in combinations(range(d), 2):
        columns.extend([[a - b for a, b in zip(columns[i], columns[j])], [a + b for a, b in zip(columns[i], columns[j])]])
    ranks = np.empty((len(exact), len(columns)), dtype=np.int64)
    for k, column in enumerate(columns):
        index = {x: i for i, x in enumerate(sorted(set(column)))}
        ranks[:, k] = [index[x] for x in column]
    del columns, column, index
    pairs = _candidates(vertices.min(axis=1), vertices.max(axis=1))
    while batch := list(islice(pairs, 8192)):
        i, j = np.array(batch).T
        a, b = cells[i], cells[j]
        common = a[:, :, None] == b[:, None, :]
        left, right = ~common.any(axis=2), ~common.any(axis=1)
        for column in ranks.T:
            u, v = column[a], column[b]
            # Values beyond a separating plane cannot have positive
            # barycentric weight. Apply only if the entire simplex is
            # on the excluded side (including equality).
            for p, q, first, second in ((u, v, left, right), (v, u, right, left)):
                high, low = p.max(axis=1), q.min(axis=1)
                separated = high <= low
                first &= (~separated[:, None]) | (p >= low[:, None])
                second &= (~separated[:, None]) | (q <= high[:, None])
        for k in np.flatnonzero(left.any(axis=1) & right.any(axis=1)):
            yield int(i[k]), int(j[k])


def _conflict(a, b, vertices):
    """Exact separation of closed simplices modulo their shared subsimplex.

    For disjoint IDs use the separating axis theorem. With shared vertices
    a strict separator must contain their affine hull. Extreme rays of the
    feasible normal cone are perpendicular to d-1 independent differences
    from a shared vertex. Their sum is strict if each required inequality
    is strict on at least one ray.
    """
    shared = a & b
    d = len(vertices[min(a)])
    origin = vertices[min(shared or a)]
    u = [tuple(p - q for p, q in zip(vertices[k], origin)) for k in sorted(a)]
    v = [tuple(p - q for p, q in zip(vertices[k], origin)) for k in sorted(b)]

    def axes():
        if shared:
            yield from combinations([r for r in u + v if any(r)], d - 1)
            return
        edges = [[tuple(p - q for p, q in zip(s, t)) for s, t in combinations(cell, 2)] for cell in (u, v)]
        if d == 2:
            for edge in edges[0] + edges[1]:
                yield (edge,)
        else:
            for e in edges[0]:
                for f in edges[1]:
                    yield e, f
            for cell in (u, v):
                for s, t, w in combinations(cell, 3):
                    yield tuple(p - q for p, q in zip(s, t)), tuple(p - q for p, q in zip(s, w))

    strict = set()
    for vectors in axes():
        if d == 2:
            ((x, y),) = vectors
            normal = (y, -x)
        else:
            (x, y, z), (r, s, t) = vectors
            normal = (y * t - z * s, z * r - x * t, x * s - y * r)
        if not any(normal):
            continue
        left, right = [[sum(p * q for p, q in zip(normal, x)) for x in cell] for cell in (u, v)]
        if shared:
            if max(left) <= min(right) or max(right) <= min(left):
                strict.update(i for i, t in enumerate(left + right) if t)
                if len(strict) == len(a) + len(b) - 2 * len(shared):
                    return False
        elif max(left) < min(right) or max(right) < min(left):
            return False
    return True


def validate_mesh(*, points, cells, require_positive=False, intersections=True, expected_measure=None, rtol=1e-10):
    """Reject inconsistent linear meshes and return incidence and SI measures.

    Global intersection checks use exact integers for binary64 coordinates.
    Disable only for local diagnostics on trusted large meshes. Supply an
    independent reference area or volume to test net domain coverage.
    """
    from .predicates import orient2d, orient3d

    x, c = _arrays(points, cells)
    d = x.shape[1]
    if type(intersections) is not bool or type(require_positive) is not bool:
        raise TypeError("Use boolean validation switches.")
    if not 0 <= rtol < 1:
        raise ValueError("Use a relative measure tolerance in [0,1).")
    if len(np.unique(c)) != len(x):
        raise ValueError("Unused point. Remove orphan nodes before assembly.")
    _, idx, counts = np.unique(x, axis=0, return_index=True, return_counts=True)
    if np.any(counts > 1):
        raise ValueError(f"Duplicate coordinates at node {idx[counts > 1][0]}. Review coincident interfaces.")
    _, idx, counts = np.unique(np.sort(c, axis=1), axis=0, return_index=True, return_counts=True)
    if np.any(counts > 1):
        raise ValueError(f"Duplicate element matching cell {idx[counts > 1][0]}.")
    v = x[c]
    edges = v[:, 1:] - v[:, :1]
    det = np.linalg.det(edges)
    scale = np.max(abs(edges), axis=(1, 2))
    uncertain = np.flatnonzero(~np.isfinite(det) | (abs(det) <= 64 * np.finfo(float).eps * scale**d))
    if len(uncertain):
        k = uncertain[0]
        sign = (orient2d if d == 2 else orient3d)(*v[k])
        reason = "Degenerate" if not sign else "Numerically unresolved"
        raise ValueError(f"{reason} Jacobian at cell {k}. Check edge lengths and coordinates.")
    if require_positive and np.any(det < 0):
        raise ValueError(f"Negative orientation at cell {np.flatnonzero(det < 0)[0]}.")
    faces, order, starts, counts, pairs = _facets(c)
    if np.any(counts > 2):
        raise ValueError(f"Non-manifold facet {faces[counts > 2][0].tolist()}.")
    # Oriented boundary coefficient for the face omitting local vertex j
    # is (-1)^j times the permutation sign needed to sort its vertices.
    side = []
    for local in combinations(range(d + 1), d):
        f = c[:, local]
        parity = sum((f[:, i] > f[:, j]).astype(int) for i, j in combinations(range(d), 2))
        side.append(np.sign(det) * (-1) ** (parity + sum(set(range(d + 1)) - set(local))))
    signs = np.stack(side, axis=1).ravel()[order]
    shared = starts[counts == 2]
    folds = np.flatnonzero(signs[shared] == signs[shared + 1])
    if len(folds):
        raise ValueError(f"Cells {pairs[folds[0]].tolist()} overlap across a shared facet.")
    if intersections:
        exact = _integers(x.tolist())
        for i, j in _unresolved_pairs(v, c, exact):
            a, b = set(c[i]), set(c[j])
            if len(a & b) != d and _conflict(a, b, exact):
                raise ValueError(f"Overlap or nonconforming contact between cells {i} and {j}. Check for hanging nodes.")
    measure = float(abs(det).sum() / (2 if d == 2 else 6))
    if not np.isfinite(measure) or measure <= 0:
        raise ValueError("Total measure outside floating-point range.")
    if expected_measure is not None and (not 0 < expected_measure < np.inf or abs(measure - expected_measure) > rtol * expected_measure):
        raise ValueError(f"Measured {measure} m^{d}, expected {expected_measure}. Check for gaps or missing regions.")
    return dict(cells=len(c), negative=int((det < 0).sum()), boundary_facets=int((counts == 1).sum()), interior_facets=len(pairs), measure=measure, intersections_checked=intersections)


def validate_surface(*, triangles):
    """Check a closed, consistently wound triangle soup before solid fitting.

    Vertices at identical binary64 coordinates are identified as in STL.
    Separate closed shells are allowed. No welding or orientation repair.
    """
    return _surface(triangles, repair=False)


def orient_surface(*, triangles):
    """Return a consistently wound copy and a face-by-face repair report.

    Use even-odd nesting for disjoint closed shells. Refuse ambiguous
    geometry rather than changing vertices or deleting triangles.
    """
    return _surface(triangles, repair=True)


def _surface(triangles, repair):
    t = np.asarray(triangles)
    if t.ndim != 3 or t.shape[1:] != (3, 3) or len(t) < 4 or t.dtype.kind not in "iuf" or not np.isfinite(t).all():
        raise ValueError("Expected at least four finite 3D triangles.")
    t = t.astype(float, copy=False)
    points, ids = np.unique(t.reshape(-1, 3), axis=0, return_inverse=True)
    faces = ids.reshape(-1, 3)
    exact = _integers(points.tolist())
    normals = []
    owners = defaultdict(list)
    incident = defaultdict(set)
    seen = set()
    for i, face in enumerate(faces):
        key = tuple(sorted(face))
        if key in seen:
            raise ValueError(f"Duplicate surface face {i}.")
        seen.add(key)
        try:
            normals.append(_normal([exact[v] for v in face]))
        except ValueError as error:
            raise ValueError(f"Degenerate surface face {i}.") from error
        for a, b in zip(face, face[[1, 2, 0]]):
            owners[min(a, b), max(a, b)].append((i, a < b))
            incident[a].add(i)
    neighbors = defaultdict(set)
    parity = {}
    for edge, group in owners.items():
        if len(group) != 2:
            raise ValueError(f"Open or non-manifold surface edge {edge} on faces {[i for i, _ in group]}.")
        (i, left), (j, right) = group
        parity[i, j] = parity[j, i] = bool(left == right)
        if left == right and not repair:
            raise ValueError(f"Inconsistent surface orientation between faces {i} and {j}.")
        neighbors[i].add(j)
        neighbors[j].add(i)

    def visit(remaining):
        pending = [remaining.pop()]
        while pending:
            reached = neighbors[pending.pop()] & remaining
            remaining.difference_update(reached)
            pending.extend(reached)

    for node, ring in incident.items():
        visit(ring)
        if ring:
            raise ValueError(f"Non-manifold surface vertex {node}. Separate touching shells.")
    remaining = set(range(len(t)))
    components = []
    flips = {}
    while remaining:
        seed = remaining.pop()
        flips[seed] = False
        pending = [seed]
        component = []
        while pending:
            i = pending.pop()
            component.append(i)
            for j in neighbors[i]:
                flip = flips[i] ^ parity[i, j]
                if j in remaining:
                    remaining.remove(j)
                    flips[j] = flip
                    pending.append(j)
                elif flips[j] != flip:
                    raise ValueError(f"Non-orientable surface near faces {i} and {j}.")
        components.append(sorted(component))
    for i, j in _candidates(t.min(axis=1), t.max(axis=1)):
        a, b = set(faces[i]), set(faces[j])
        shared = a & b
        if not shared:
            conflict = triangles_intersect(t[i], t[j])
        else:
            origin = exact[min(shared)]
            normal = normals[i]
            if all(_dot(normal, _sub(exact[k], origin)) == 0 for k in b - a):
                # Coplanar rays span only a plane. Drop a nonzero normal
                # coordinate to obtain an injective 2D representation.
                axis = next(k for k, v in enumerate(normal) if v)
                planar = {k: exact[k][:axis] + exact[k][axis + 1 :] for k in a | b}
                conflict = _conflict(a, b, planar)
            else:
                conflict = len(shared) == 1 and _conflict(a, b, exact)
        if conflict:
            raise ValueError(f"Self-intersection between surface faces {i} and {j}.")
    # For embedded shells one vertex determines containment. First make
    # each component internally consistent so parity queries are defined.
    oriented = t.copy() if repair else t
    reverse = [i for i in range(len(t)) if flips[i]]
    if reverse:
        oriented[reverse] = oriented[reverse, ::-1]
    bounds = [(t[group].min(axis=(0, 1)), t[group].max(axis=(0, 1))) for group in components]
    inward = []
    for group in components:
        probe = t[group[0], 0]
        depth = sum(classify_solid(probe, oriented[other]) > 0 for other, (low, high) in zip(components, bounds) if other is not group and np.all(probe >= low) and np.all(probe <= high))
        # Sum exact scalar triple products in common integer units.
        signed = sum((-1 if flips[i] else 1) * _dot(exact[faces[i, 0]], normals[i]) for i in group)
        if not signed:
            raise ValueError(f"Zero enclosed volume at surface face {group[0]}.")
        if (signed < 0) != bool(depth % 2):
            inward.append(group[0])
            if repair:
                oriented[group] = oriented[group, ::-1]
                for i in group:
                    flips[i] = not flips[i]
    summary = dict(vertices=len(points), edges=len(owners), faces=len(t), shells=len(components), reversed_shell_seeds=inward)
    if not repair:
        return summary
    changes = [dict(face=i, original=t[i].tolist(), replacement=oriented[i].tolist()) for i in range(len(t)) if flips[i]]
    return oriented, dict(before=summary, changes=changes, after=validate_surface(triangles=oriented))
