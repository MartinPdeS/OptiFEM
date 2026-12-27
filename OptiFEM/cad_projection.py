"""Vectorized distances to the supporting geometry of an OCC face."""

import numpy as np


def _analytic(model, face):
    kind = model.getType(2, face)
    if kind not in {"Sphere", "Cylinder", "Plane", "Torus"}:
        return None
    lo, hi = model.getParametrizationBounds(2, face)
    mid = (lo + hi) / 2
    if not np.isfinite(mid).all():
        return None
    if kind == "Plane":
        origin = model.getValue(2, face, mid)
        normal = model.getNormal(face, mid)
        if not np.isclose(np.linalg.norm(normal), 1, rtol=1e-12):
            return None
        return lambda x: abs((x - origin) @ normal)

    # OCC elementary surfaces use radians around their axis. Opposite
    # equatorial points determine the center even on a trimmed patch.
    v = 0 if kind in ("Sphere", "Torus") else mid[1]
    ring = np.asarray(model.getValue(2, face, [0, v, np.pi / 2, v, np.pi, v, 3 * np.pi / 2, v])).reshape(4, 3)
    origin = (ring[0] + ring[2]) / 2
    radius = np.linalg.norm(ring[0] - origin)
    if not 0 < radius < np.inf or np.linalg.norm((ring[1] + ring[3]) / 2 - origin) > radius * 1e-12:
        return None
    axis = np.cross((ring[0] - origin) / radius, (ring[1] - origin) / radius)
    if not abs(np.linalg.norm(axis) - 1) <= 1e-12:
        return None
    axis /= np.linalg.norm(axis)

    if kind == "Torus":
        inner = model.getValue(2, face, [0, np.pi])
        minor = np.linalg.norm(inner - ring[0]) / 2
        major = radius - minor
        if not 0 < minor < major:
            return None

    def distances(points):
        offset = points - origin
        if kind in ("Cylinder", "Torus"):
            z = offset @ axis
            offset = offset - z[:, None] * axis
            if kind == "Torus":
                return abs(np.hypot(np.linalg.norm(offset, axis=1) - major, z) - minor)
        return abs(np.linalg.norm(offset, axis=1) - radius)

    check = model.getValue(2, face, np.vstack([lo, mid, hi]).ravel()).reshape(-1, 3)
    if not np.all(distances(check) <= radius * 1e-11):
        return None
    return distances


def distance_query(model, face):
    """Build once per face. Retain the general OCC path for free-form surfaces."""
    query = _analytic(model, face)

    def distance(points):
        if query is None:
            closest, _ = model.getClosestPoint(2, face, points.ravel())
            if len(closest) != points.size:
                raise ValueError(f"Projection failed on CAD face {face}.")
            values = np.linalg.norm(points - np.asarray(closest).reshape(-1, 3), axis=1)
            if model.getType(2, face) == "Surface of Revolution":
                _revolution_witness(model, face, points, values)
        else:
            values = query(points)
        if not np.isfinite(values).all():
            raise ValueError(f"Projection failed on CAD face {face}.")
        return values

    return distance


def surface_parameters(model, face):
    """Retrieve face-specific parameters including reparametrized trim nodes."""
    if model.getType(2, face) != "BSpline surface":
        return None
    ids, _, uv = model.mesh.getNodes(2, face, True, True)
    if not len(ids) or len(uv) != 2 * len(ids) or not np.isfinite(uv).all():
        return None
    order = np.argsort(ids)
    return ids[order], uv.reshape(-1, 2)[order]


def spline_distances(model, face, data, triangles, edges, points, fallback):
    """Project locally from interpolated nodal UV, falling back across seams.

    Every accepted candidate is an actual point evaluated on the owning
    supporting surface. Its distance is an upper bound on the true minimum.
    """
    ids, uv = data
    lo, hi = model.getParametrizationBounds(2, face)
    widths = hi - lo
    if not np.all(np.isfinite(widths) & (widths > 0)):
        return fallback(points)
    guesses = []
    local = []
    for group in (triangles, edges):
        indices = np.searchsorted(ids, group)
        if np.any(indices >= len(ids)) or not np.array_equal(ids[indices], group):
            return fallback(points)
        values = uv[indices]
        guesses.append(values.mean(axis=1))
        local.append(np.all(np.ptp(values, axis=1) < 0.5 * widths, axis=1))
    params = np.vstack(guesses)
    active = np.flatnonzero(np.concatenate(local))
    answer = np.full(len(points), np.inf)
    for _ in range(5):
        if not len(active):
            break
        q = params[active]
        residual = model.getValue(2, face, q.ravel()).reshape(-1, 3) - points[active]
        derivatives = model.getDerivative(2, face, q.ravel()).reshape(-1, 2, 3)
        gram = derivatives @ derivatives.transpose(0, 2, 1)
        rhs = np.einsum("ijk,ik->ij", derivatives, residual)
        valid = np.linalg.det(gram) > 1e-12 * np.square(np.trace(gram, axis1=1, axis2=2))
        live = active[valid]
        step = np.linalg.solve(gram[valid], rhs[valid, :, None])[:, :, 0]
        converged = np.all(abs(step) <= 1e-10 * widths, axis=1)
        answer[live[converged]] = np.linalg.norm(residual[valid][converged], axis=1)
        candidate = q[valid] - step
        keep = (~converged) & np.all((candidate >= lo) & (candidate <= hi) & (abs(step) < 0.25 * widths), axis=1)
        active = live[keep]
        params[active] = candidate[keep]
    missing = ~np.isfinite(answer)
    if missing.any():
        answer[missing] = fallback(points[missing])
    return answer


def _revolution_witness(model, face, points, values):
    """Check distant OCC stationary points with actual samples on the same support.

    A revolution patch can return a stationary point on the opposite meridian.
    Search the bounded UV rectangle and refine locally. Every update uses a
    surface evaluation, so a failed search can only leave an overestimate.
    """
    bounds = np.asarray(model.getBoundingBox(2, face))
    ids = np.flatnonzero(values > 0.01 * np.linalg.norm(bounds[3:] - bounds[:3]))
    if not len(ids):
        return
    lo, hi = model.getParametrizationBounds(2, face)
    if not np.all(np.isfinite([lo, hi])) or np.any(hi <= lo):
        return
    divisions = np.array([24, 6])
    coarse = lo + np.indices(divisions + 1).reshape(2, -1).T * ((hi - lo) / divisions)
    xyz = np.asarray(model.getValue(2, face, coarse.ravel())).reshape(-1, 3)
    stencil = np.indices((3, 3)).reshape(2, -1).T - 1
    for start in range(0, len(ids), 512):
        block = ids[start : start + 512]
        x = points[block, None, :]
        uv = coarse[np.linalg.norm(x - xyz, axis=2).argmin(axis=1)]
        step = (hi - lo) / divisions
        for _ in range(10):
            step *= 0.5
            trial = np.clip(uv[:, None, :] + stencil * step, lo, hi)
            candidates = np.asarray(model.getValue(2, face, trial.ravel())).reshape(len(block), 9, 3)
            distances = np.linalg.norm(candidates - x, axis=2)
            index = np.arange(len(block)), distances.argmin(axis=1)
            uv = trial[index]
            values[block] = np.minimum(values[block], distances[index])
