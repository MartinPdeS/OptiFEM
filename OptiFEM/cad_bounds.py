"""One-sided distance enclosures for linear triangles on trimmed OCC faces."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np

from .predicates import orient2d


@dataclass(frozen=True)
class FaceDistanceBound:
    """Conditional upper bound in metres, including unresolved patches."""

    upper_m: float
    patches: int
    depth: int
    convex_plane: bool


def _check_limits(max_deviation, witness_error_m):
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in (max_deviation, witness_error_m)) or not 0 <= witness_error_m < max_deviation:
        raise ValueError("Strict verification requires finite 0 <= witness_error_m < max_deviation in metres.")


def _convex_plane(cad, face):
    """Prove convexity for a single polygonal wire in a planar projection."""
    model = cad.model
    if model.getType(2, face) != "Plane":
        return False
    _, loops = cad.occ.getCurveLoops(face)
    if len(loops) != 1 or not 3 <= len(loops[0]) <= 64:
        return False
    edges = []
    points = {}
    for edge in loops[0]:
        tag = abs(int(edge))
        if model.getType(1, tag) != "Line":
            return False
        ends = model.getBoundary([(1, tag)], oriented=False)
        if len(ends) != 2:
            return False
        a, b = (int(t) for _, t in ends)
        edges.append((a, b))
        for vertex in (a, b):
            points[vertex] = model.getValue(0, vertex, [])
    if len(points) != len(edges) or len({tuple(sorted(e)) for e in edges}) != len(edges):
        return False
    # In a nondegenerate projection each edge must strictly support the hull.
    # This rejects concavities, crossings, holes and collinear ambiguity.
    # A thin rotated polygon may have its shortest span along a direction
    # parallel to the plane. Drop the dominant normal coordinate instead.
    lo, hi = model.getParametrizationBounds(2, face)
    normal = model.getNormal(face, 0.5 * lo + 0.5 * hi)
    if not np.isfinite(normal).all() or np.max(np.abs(normal)) < 0.5:
        return False
    axis = int(np.argmax(np.abs(normal)))
    xy = {i: np.delete(p, axis) for i, p in points.items()}
    for a, b in edges:
        sides = {orient2d(xy[a], xy[b], p) for i, p in xy.items() if i not in (a, b)}
        if 0 in sides or len(sides) != 1:
            return False
    return True


def _members(model, face, uv):
    """Gmsh returns a count, so isolate any rejected parameters by bisection."""
    mask = np.empty(len(uv), dtype=bool)
    pending = [(0, len(uv))]
    while pending:
        start, stop = pending.pop()
        count = model.isInside(2, face, uv[start:stop].ravel(), parametric=True)
        if not 0 <= count <= stop - start:
            raise ValueError(f"Invalid trim classification on face {face}.")
        if count in (0, stop - start):
            mask[start:stop] = bool(count)
        else:
            mid = (start + stop) // 2
            pending.extend(((start, mid), (mid, stop)))
    return mask


def _witnesses(cad, face, points_m):
    """Return feasible candidates. No assumption of nearest projection is needed."""
    model = cad.model
    x = points_m / cad.unit
    _, uv = model.getClosestPoint(2, face, x.ravel())
    if len(uv) != 2 * len(x) or not np.isfinite(uv).all():
        raise ValueError(f"Invalid surface projection on face {face}.")
    uv = np.asarray(uv).reshape(-1, 2)
    inside = _members(model, face, uv)
    points = np.empty_like(x)
    if inside.any():
        points[inside] = model.getValue(2, face, uv[inside].ravel()).reshape(-1, 3)
    if not inside.all():
        # A supporting-plane projection can lie deep inside a bore. The
        # nearest point on a bounded trim is still a valid upper witness.
        outside = x[~inside]
        best = np.full(len(outside), np.inf)
        chosen = np.empty_like(outside)
        for _, edge in model.getBoundary([(2, face)], oriented=False, combined=False):
            if model.getType(1, edge) == "Unknown":
                continue
            lo, hi = model.getParametrizationBounds(1, edge)
            if len(lo) != 1 or len(hi) != 1 or not -np.inf < lo[0] < hi[0] < np.inf:
                continue
            projected, _ = model.getClosestPoint(1, edge, outside.ravel())
            # Some Gmsh versions return zero edge parameters for every query.
            t = model.getParametrization(1, edge, projected)
            if len(t) != len(outside) or not np.isfinite(t).all():
                continue
            candidate = model.getValue(1, edge, np.clip(t, lo, hi)).reshape(-1, 3)
            distance = np.linalg.norm(outside - candidate, axis=1)
            better = distance < best
            best[better] = distance[better]
            chosen[better] = candidate[better]
        if not np.isfinite(best).all():
            raise ValueError(f"No bounded trim witness on face {face}.")
        points[~inside] = chosen
    if not np.isfinite(points).all():
        raise ValueError(f"Nonfinite witness on face {face}.")
    return points * cad.unit


def _up(values):
    return np.nextafter(values, np.inf)


def _length(delta):
    """Upper bound for a norm given correctly rounded coordinate differences."""
    diff = _up(np.abs(delta))
    x, y, z = np.moveaxis(_up(diff * diff), -1, 0)
    return _up(np.sqrt(_up(_up(x + y) + z)))


def _split(triangles):
    a, b, c = np.moveaxis(triangles, 1, 0)
    ab, bc, ca = (a + b) * 0.5, (b + c) * 0.5, (c + a) * 0.5
    return [np.stack(group, axis=1) for group in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]


def bound_face_distance(*, cad, face, triangles_m, max_deviation, witness_error_m, max_patches=500000, max_depth=12):
    """Bound distance from every point of linear triangles to one trimmed face.

    Supply (n,3,3) binary64 triangle coordinates in metres and the maximum
    distance in metres of any evaluated witness to the true trimmed face.
    This external error allowance must cover CAD classification, evaluation,
    geometry representation and scaling. It is not inferred from samples.
    Assumes valid OCC topology, faithful polygon convexity and IEEE binary64
    arithmetic with gradual underflow. The returned bound can exceed the
    request when the patch or depth budget is exhausted.
    """
    _check_limits(max_deviation, witness_error_m)
    data = np.asarray(triangles_m)
    if data.dtype.kind not in "iuf" or data.ndim != 3 or data.shape[1:] != (3, 3) or not len(data) or not np.isfinite(data).all():
        raise ValueError("Supply finite triangle coordinates in metres with shape (n,3,3).")
    if type(max_patches) is not int or max_patches < len(data) or type(max_depth) is not int or not 0 <= max_depth <= 24:
        raise ValueError("Provide at least one patch per triangle and a depth from 0 to 24.")
    triangles = data.astype(np.float64, copy=False)
    if not np.isfinite(triangles).all() or not 0 < cad.unit < np.inf:
        raise ValueError("Check binary64 triangle coordinates and positive CAD scale.")
    # Keep the error allowance rounded upward after any scalar conversion.
    witness_error_m = _up(float(witness_error_m))
    convex = _convex_plane(cad, face)
    upper = 0.0
    depth = 0
    # Count the root patches up front. Each split reserves four further
    # visits, so no triangle is silently dropped when the budget runs out.
    visits = len(data)
    pending = [(triangles[i : i + 2048], 0, 0.0) for i in range(0, len(data), 2048)]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            while pending:
                block, level, padding = pending.pop()
                depth = max(depth, level)
                if convex:
                    vertices, idx = np.unique(block.reshape(-1, 3), axis=0, return_inverse=True)
                    target = _witnesses(cad, face, vertices)[idx].reshape(block.shape)
                else:
                    target = _witnesses(cad, face, block.mean(axis=1))[:, None, :]
                radii = _up(_up(_length(block - target).max(axis=1) + witness_error_m) + padding)
                if not np.isfinite(radii).all():
                    raise ValueError(f"Nonfinite distance bound on face {face}.")
                refine = radii > max_deviation
                if convex or level == max_depth or not refine.any() or visits + 4 * int(refine.sum()) > max_patches:
                    upper = max(upper, float(radii.max()))
                    continue
                upper = max(upper, float(radii[~refine].max(initial=0)))
                unresolved = block[refine]
                visits += 4 * len(unresolved)
                # The rounded midpoint differs from the exact midpoint
                # by at most one ulp per component at the block scale.
                # Accumulated displacement transfers via barycentric weights.
                step = _up(3 * np.spacing(np.abs(unresolved).max()))
                pad = _up(padding + step)
                pending.extend((child, level + 1, pad) for child in _split(unresolved))
    except FloatingPointError as error:
        raise ValueError(f"Unresolved numerical range on CAD face {face}.") from error
    except Exception as error:
        if type(error) is not Exception:
            raise
        # The Gmsh Python binding reports unavailable geometry as Exception.
        raise ValueError(f"Cannot establish a CAD witness on face {face}: {error}") from error
    return FaceDistanceBound(upper, visits, depth, convex)
