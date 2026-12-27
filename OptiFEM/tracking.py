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
        if np.any(norms == 0) or not np.isfinite(norms).all():
            raise ValueError("No common resolved physical field for mode tracking")
        result.append(matrix / norms)
    return tuple(result)


def track_modes(*, results, degeneracy_tolerance: float = 1e-8, minimum_overlap: float = 0.0) -> list[VectorModes]:
    """Assign branches and align phases across an ordered parameter sweep.

    Parameters
    ----------
    results : sequence of VectorModes
        The first sample sets the branch count. Later samples may contain
        extra candidates. Meshes may differ in a common coordinate frame.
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
        aligned, _ = _align(last=tracked[-1], current=current, tolerance=tolerance)
        if np.any(aligned.tracking_confidence < threshold):
            raise ValueError(f"Mode tracking confidence {aligned.tracking_confidence.min():.4g} below requested minimum")
        tracked.append(aligned)
    if not tracked:
        raise ValueError("Expected at least one mode result")
    return tracked


def _align(*, last, current, tolerance):
    """Align the best subset and return its column indices for solver recycling."""
    count = len(current.effective_indices)
    if len(last.effective_indices) > count:
        raise ValueError("Too few candidates for the tracked branches")
    count = len(last.effective_indices)
    left, right = _sample_fields(left=last, right=current)
    overlap = left.conj().T @ right
    # Pad with zero-score rows for candidates outside the tracked set.
    scores = np.zeros((overlap.shape[1], overlap.shape[1]))
    scores[:count] = abs(overlap)
    order = _assignment(scores=scores)[:count]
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
    aligned = current._transform(order=order, scale=np.exp(-1j * np.angle(matched)))
    return replace(aligned, tracking_confidence=confidence), order


def _reversal(*, previous, current, degeneracy_tolerance):
    """Detect an ordering reversal of resolved real indices."""
    a, b = previous.effective_indices.real, current.effective_indices.real
    i, j = np.triu_indices(len(a), 1)
    before, after = a[i] - a[j], b[i] - b[j]
    resolved = np.minimum(abs(before), abs(after)) > degeneracy_tolerance
    return np.any(resolved & (before * after < 0))


class ModeSweepError(RuntimeError):
    """Unresolved optical step with completed samples in accepted."""

    def __init__(self, message, *, accepted):
        super().__init__(message)
        self.accepted = tuple(accepted)


def adaptive_mode_sweep(*, solve, wavelengths, minimum_overlap=0.95, degeneracy_tolerance=1e-8, max_depth=6, index_tolerance=None) -> list[VectorModes]:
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
        Maximum bisections per interval. ModeSweepError retains accepted samples.
    index_tolerance : float, optional
        Maximum midpoint deviation from linear interpolation in complex
        effective index. Probes each interval even with stable field shapes.
        A feature narrower than the probes may still be missed.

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
    if index_tolerance is not None and not 0 < index_tolerance < np.inf:
        raise ValueError("Use a positive finite index tolerance.")
    accepted = []
    cache = {}

    def sample(*, wavelength):
        """Keep midpoint probes until their interval has been processed."""
        if wavelength not in cache:
            try:
                cache[wavelength] = solve(wavelength=wavelength)
            except RuntimeError as error:
                raise ModeSweepError(f"Optical solve failed at {wavelength:g} m: {error}", accepted=accepted) from error
        return cache[wavelength]

    accepted.extend(track_modes(results=[sample(wavelength=grid[0])]))
    for wave in grid[1:]:
        cache.clear()
        pending = [(sample(wavelength=wave), 0)]
        while pending:
            candidate, depth = pending.pop()
            previous = accepted[-1]
            current = track_modes(results=[previous, candidate], degeneracy_tolerance=degeneracy_tolerance)[-1]
            # An apparent reversal can have nearly unit overlap when a coarse
            # step skips both sides of an avoided crossing.
            reversal = _reversal(previous=previous, current=current, degeneracy_tolerance=degeneracy_tolerance)
            middle = (previous.wavelength + candidate.wavelength) / 2
            resolved = current.tracking_confidence.min() >= minimum_overlap and not reversal
            if resolved and index_tolerance is not None:
                probe = track_modes(results=[previous, sample(wavelength=middle)], degeneracy_tolerance=degeneracy_tolerance)[-1]
                deviation = abs(probe.effective_indices - (previous.effective_indices + current.effective_indices) / 2)
                resolved = probe.tracking_confidence.min() >= minimum_overlap and deviation.max() <= index_tolerance
            if resolved:
                cache.pop(middle, None)
                accepted.append(current)
                continue
            if depth >= max_depth or not previous.wavelength < middle < candidate.wavelength:
                raise ModeSweepError(f"Unresolved mode interval from {previous.wavelength:g} to {candidate.wavelength:g} m. Increase wavelength sampling.", accepted=accepted)
            pending.extend([(candidate, depth + 1), (sample(wavelength=middle), depth + 1)])
    return accepted
