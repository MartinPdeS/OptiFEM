"""One-to-one optical mode tracking across fixed and changing meshes."""

from dataclasses import replace
import numpy as np
from .core.arrays import _real
from .vector_modes import VectorModes


def _assignment(*, scores: np.ndarray) -> np.ndarray:
    """Maximize total overlap using shortest augmenting paths for a square matrix."""
    count = len(scores)
    rows = np.zeros(count + 1, dtype=int)
    previous = np.zeros_like(rows)
    row_price = np.zeros(count + 1)
    column_price = np.zeros(count + 1)
    for row in range(1, count + 1):
        rows[0] = row
        column = 0
        distance = np.full(count + 1, np.inf)
        visited = np.zeros(count + 1, dtype=bool)
        while rows[column]:
            visited[column] = True
            active = rows[column]
            free = np.flatnonzero(~visited)
            cost = 1 - scores[active - 1, free - 1] - row_price[active] - column_price[free]
            changed = cost < distance[free]
            distance[free[changed]] = cost[changed]
            previous[free[changed]] = column
            column = free[np.argmin(distance[free])]
            step = distance[column]
            row_price[rows[visited]] += step
            column_price[visited] -= step
            distance[free] -= step
        while column:
            rows[column] = rows[previous[column]]
            column = previous[column]
    return np.argsort(rows[1:])


def _sample_fields(*, left: VectorModes, right: VectorModes) -> tuple[np.ndarray, np.ndarray]:
    """Sample electric fields on common physical cells with area weights.

    Across meshes use symmetric nearest-centroid interpolation. Each mesh
    contributes its own quadrature to reduce directional sampling bias.
    """
    modes = (left, right)
    fields = [mode.electric for mode in modes]
    if left.space is right.space:
        weight = np.sqrt(np.minimum(left.physical_weights, right.physical_weights))[:, None, None]
        samples = [weight * field for field in fields]
    else:
        centers = []
        for mode in modes:
            space = mode.space
            coordinates = space.points[space.cells]
            centers.append(coordinates.mean(axis=1) if space.order == 1 else (4 * coordinates[:, 3:].sum(axis=1) - coordinates[:, :3].sum(axis=1)) / 9)
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            cKDTree = None
        parts = [[], []]
        for source, target in ((0, 1), (1, 0)):
            points = centers[source]
            other = centers[target]
            if cKDTree is not None:
                nearest = cKDTree(other).query(points)[1]
            else:
                chunk = max(1, 500000 // len(other))
                nearest = np.concatenate([np.argmin(np.sum((points[i : i + chunk, None] - other) ** 2, axis=2), axis=1) for i in range(0, len(points), chunk)])
            bounds = modes[target].space.points
            common = np.all((points >= bounds.min(axis=0)) & (points <= bounds.max(axis=0)), axis=1)
            common &= modes[target].physical_weights[nearest] > 0
            weights = np.sqrt(modes[source].physical_weights * common)[:, None, None]
            parts[source].append(weights * fields[source])
            parts[target].append(weights * fields[target][nearest])
        samples = [np.concatenate(group) for group in parts]
    result = []
    for field in samples:
        matrix = field.reshape(-1, field.shape[-1])
        norms = np.linalg.norm(matrix, axis=0)
        if np.any(norms == 0):
            raise ValueError("No common resolved physical field for mode tracking")
        result.append(matrix / norms)
    return tuple(result)


def track_modes(*, results, degeneracy_tolerance: float = 1e-8, minimum_overlap: float = 0.0) -> list[VectorModes]:
    """Assign branches and align phases across an ordered parameter sweep.

    Parameters
    ----------
    results : sequence of VectorModes
        Equal mode counts in a common coordinate frame. Meshes may differ.
    degeneracy_tolerance : float
        Absolute complex index separation for identifying a near-degenerate group.
    minimum_overlap : float
        Reject matches below this confidence, between zero and one.

    Returns
    -------
    list of VectorModes
        New results with tracking_confidence per mode. At degeneracies the
        confidence is the smallest cosine of the principal angles between
        matched subspaces. No linear combinations of distinct eigenpairs are made.
    """
    tolerance, threshold = _real(values=[degeneracy_tolerance, minimum_overlap], name="tracking controls")
    if tolerance < 0 or not 0 <= threshold <= 1:
        raise ValueError("Invalid tracking controls")
    tracked = []
    for current in results:
        count = len(current.effective_indices)
        if not tracked:
            tracked.append(replace(current, tracking_confidence=np.ones(count)))
            continue
        last = tracked[-1]
        if len(last.effective_indices) != count:
            raise ValueError("Tracking requires equal mode counts")
        left, right = _sample_fields(left=last, right=current)
        overlap = left.conj().T @ right
        order = _assignment(scores=np.abs(overlap))
        matched = overlap[np.arange(count), order]
        confidence = np.minimum(1, abs(matched))
        # A basis may rotate arbitrarily inside a degenerate eigenspace.
        # Compare whole subspaces when either side of a step is degenerate.
        connected = np.eye(count, dtype=bool)
        for indices in (last.effective_indices, current.effective_indices[order]):
            connected |= abs(indices[:, None] - indices[None, :]) <= tolerance
        remaining = np.ones(count, dtype=bool)
        while remaining.any():
            group = connected[remaining.argmax()].copy()
            while True:
                expanded = connected[group].any(axis=0)
                if np.array_equal(expanded, group):
                    break
                group = expanded
            remaining[group] = False
            if group.sum() > 1:
                bases = []
                for matrix in (left[:, group], right[:, order[group]]):
                    basis, values, _ = np.linalg.svd(matrix, full_matrices=False)
                    if values[-1] <= 1e-10 * values[0]:
                        raise ValueError("Rank-deficient mode group")
                    bases.append(basis)
                confidence[group] = min(1, np.linalg.svd(bases[0].conj().T @ bases[1], compute_uv=False)[-1])
        if np.any(confidence < threshold):
            raise ValueError(f"Mode tracking confidence {confidence.min():.4g} below requested minimum")
        aligned = current._transform(order=order, scale=np.exp(-1j * np.angle(matched)))
        tracked.append(replace(aligned, tracking_confidence=confidence))
    if not tracked:
        raise ValueError("Expected at least one mode result")
    return tracked


def adaptive_mode_sweep(*, solve, wavelengths, minimum_overlap=0.95, degeneracy_tolerance=1e-8, max_depth=6) -> list[VectorModes]:
    """Refine spectral intervals with ambiguous field matches or fast relative motion.

    Parameters
    ----------
    solve : callable
        Accepts wavelength in metres as a keyword and returns VectorModes.
        Supply a common mode count and spectral window throughout the scan.
    wavelengths : array_like
        Increasing vacuum wavelengths (m), at least two.
    minimum_overlap : float
        Required normalized mode or degenerate subspace overlap, in (0, 1].
    degeneracy_tolerance : float
        Dimensionless index gap treated as an unresolved eigenspace.
    max_depth : int
        Maximum bisections per interval. A missed threshold raises RuntimeError.

    Returns
    -------
    list of VectorModes
        Includes inserted samples in wavelength order. At exact degeneracy
        only the subspace is identifiable. Unsampled narrow crossings can
        still escape detection. Check against a finer initial sweep.
    """
    grid = _real(values=wavelengths, name="wavelengths")
    if grid.ndim != 1 or len(grid) < 2 or grid.min() <= 0 or np.any(np.diff(grid) <= 0) or not 0 < minimum_overlap <= 1 or not 0 <= degeneracy_tolerance < np.inf or type(max_depth) is not int or not 0 <= max_depth <= 12:
        raise ValueError("Check the wavelength grid, tracking tolerances and bisection depth.")
    accepted = track_modes(results=[solve(wavelength=grid[0])])
    for wave in grid[1:]:
        pending = [(solve(wavelength=wave), 0)]
        while pending:
            candidate, depth = pending.pop()
            previous = accepted[-1]
            current = track_modes(results=[previous, candidate], degeneracy_tolerance=degeneracy_tolerance)[-1]
            # An apparent reversal can have nearly unit overlap when a coarse
            # step skips both sides of an avoided crossing.
            a, b = previous.effective_indices.real, current.effective_indices.real
            i, j = np.triu_indices(len(a), 1)
            before, after = a[i] - a[j], b[i] - b[j]
            resolved = np.minimum(abs(before), abs(after)) > degeneracy_tolerance
            reversal = np.any(resolved & (before * after < 0))
            if current.tracking_confidence.min() >= minimum_overlap and not reversal:
                accepted.append(current)
                continue
            middle = (previous.wavelength + candidate.wavelength) / 2
            if depth >= max_depth or not previous.wavelength < middle < candidate.wavelength:
                raise RuntimeError(f"Unresolved mode crossing between {previous.wavelength:g} and {candidate.wavelength:g} m")
            pending.extend([(candidate, depth + 1), (solve(wavelength=middle), depth + 1)])
    return accepted
