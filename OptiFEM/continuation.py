"""Transactional continuation of optical eigenmodes on waveguide sections."""

from dataclasses import replace
import numpy as np
from ._native import ConvergenceError
from .maxwell import MaxwellSolver
from .tracking import ModeSweepError, _align, _reversal
from .vector_modes import VectorModes
from .waveguide import WaveguideMesh


class ModeTracker:
    """Track one ordered optical sweep. Use a separate instance per job.

    Parameters
    ----------
    minimum_overlap : float
        Minimum accepted field or degenerate subspace overlap per step.
    degeneracy_tolerance : float
        Absolute complex index separation for grouping eigenvalues.
    minimum_physical_fraction : float
        Reject modes below this fraction of sampled electric intensity
        outside the PML. A heuristic for absorber modes, not a proof of
        confinement. Set to zero when studying radiation modes.

    Attributes
    ----------
    previous : VectorModes or None
        Last committed sample. A failed step leaves it available for retry.
    attempts, inserted, peak_count : int
        Solves attempted, intermediate steps accepted and largest candidate
        pool for the most recent request.
    """

    def __init__(self, *, minimum_overlap=0.95, degeneracy_tolerance=1e-8, minimum_physical_fraction=0.01):
        if not 0 < minimum_overlap <= 1 or not 0 <= degeneracy_tolerance < np.inf or not 0 <= minimum_physical_fraction <= 1:
            raise ValueError("Check overlap, degeneracy and physical intensity thresholds.")
        self.minimum_overlap = minimum_overlap
        self.degeneracy_tolerance = degeneracy_tolerance
        self.minimum_physical_fraction = minimum_physical_fraction
        self.previous = None
        self._solver = None
        self._seed = []
        self._tensor = None
        self._pool = 0
        self.attempts = self.inserted = self.peak_count = 0

    def solve(self, *, section: WaveguideMesh, wavelength: float, target_index: complex, count: int = 1, candidate_limit=None, max_depth=0, temperature=None, electric_field=None, order=1, symmetry_x=None, symmetry_y=None, **options) -> VectorModes:
        """Advance to one requested sample with bounded recovery.

        Parameters
        ----------
        section : WaveguideMesh
            Current material partition. Only identical meshes reuse vectors.
        wavelength : float
            Vacuum wavelength in metres.
        target_index : complex
            Starting effective index for the shift-invert search.
        count, candidate_limit : int
            Reported branches (fixed) and maximum trial modes. By default
            try up to max(4, count + 2) on a failed match.
        max_depth : int
            Allow up to this many bisection levels (0–6). Enable only for
            pure wavelength sweeps with fixed geometry, bias and temperature.
        temperature, electric_field : optional
            Bias data as in WaveguideMesh.solve.
        order, symmetry_x, symmetry_y, options
            MaxwellSolver discretization, symmetry and solve controls.

        Returns
        -------
        VectorModes
            Aligned requested modes. Confidence is the minimum over the
            accepted path. Intermediate fields are discarded.
        """
        if type(count) is not int or count < 1 or type(max_depth) is not int or not 0 <= max_depth <= 6:
            raise ValueError("Use a positive mode count and a depth from 0 to 6.")
        if self.previous is not None and len(self.previous.effective_indices) != count:
            raise ValueError("Start a new tracker when changing the branch count.")
        if candidate_limit is None:
            candidate_limit = max(4, count + 2)
        if type(candidate_limit) is not int or candidate_limit < count:
            raise ValueError("The candidate limit must cover all requested modes.")
        solver = self._solver
        if solver is None or (solver.order, solver.symmetry_x, solver.symmetry_y) != (order, symmetry_x, symmetry_y) or not np.array_equal(solver.space.points, section.space.points) or not np.array_equal(solver.space.cells, section.space.cells):
            solver = MaxwellSolver(space=section.space, order=order, symmetry_x=symmetry_x, symmetry_y=symmetry_y)
            if self.previous is not None and max_depth:
                raise ValueError("Wavelength bisection requires an unchanged mesh and boundary basis.")
        self.attempts = self.inserted = self.peak_count = 0
        confidence = np.ones(count)

        def advance(*, wave, depth, previous, seed, tensor):
            """Commit a trial only after overlap and physical checks pass."""
            coefficients = section._coefficients(wavelength=wave, temperature=temperature, electric_field=electric_field)
            current_tensor = np.ndim(coefficients.get("permittivity")) == 3
            shift = target_index
            if previous is not None and wave != previous.wavelength:
                shift = previous.effective_indices.mean()
            # A clustered spectrum generally needs the same search width at
            # the next wavelength. Reuse it instead of failing a narrow solve.
            width = min(candidate_limit, max(count, self._pool)) if seed else count
            trials = [(width, shift)]
            # A small offset also recovers a singular shift exactly on an eigenvalue.
            alternate = target_index if shift != target_index else target_index + max(1, abs(target_index)) * 1e-6
            trials.append((candidate_limit, alternate))
            for trial, (pool, center) in enumerate(trials):
                self.attempts += 1
                self.peak_count = max(pool, self.peak_count)
                recycle = seed.copy() if tensor == current_tensor and not trial else []
                try:
                    raw = solver.solve(wavelength=wave, target_index=center, count=pool, _recycle=recycle, **coefficients, **options)
                except ConvergenceError as error:
                    reason = str(error)
                    continue
                raw = section._annotate(modes=raw)
                keep = raw.resolved_modes(minimum_physical_fraction=self.minimum_physical_fraction, residual_tolerance=options.get("rtol", 1e-8))
                if np.count_nonzero(keep) < count:
                    reason = "too few independent physical fields. Check mesh resolution and PML thickness"
                    continue
                valid = np.flatnonzero(keep)
                if previous is None:
                    # Preserve ranking about the user's target after a shifted retry.
                    selected = valid
                    if trial:
                        selected = valid[np.argsort(abs(raw.effective_indices[valid] - target_index))[:count]]
                        raw = raw._transform(order=selected, scale=np.ones(count))
                    modes = replace(raw, tracking_confidence=np.ones(count))
                else:
                    if not keep.all():
                        raw = raw._transform(order=valid, scale=np.ones(len(valid)))
                    modes, order_indices = _align(last=previous, current=raw, tolerance=self.degeneracy_tolerance)
                    selected = valid[order_indices]
                score = modes.tracking_confidence.min()
                if score < self.minimum_overlap:
                    reason = f"overlap {score:.3%} below {self.minimum_overlap:.1%}"
                    continue
                if previous is not None and max_depth and _reversal(previous=previous, current=modes, degeneracy_tolerance=self.degeneracy_tolerance):
                    reason = "unresolved mode crossing"
                    break
                np.minimum(confidence, modes.tracking_confidence, out=confidence)
                return modes, [recycle[0][:, selected]], current_tensor
            # Failed candidate sets can hold large field/iteration buffers.
            raw = modes = recycle = None
            if previous is not None and depth < max_depth:
                middle = (previous.wavelength + wave) / 2
                if middle not in (previous.wavelength, wave):
                    intermediate, vectors, kind = advance(wave=middle, depth=depth + 1, previous=previous, seed=seed, tensor=tensor)
                    self.inserted += 1
                    return advance(wave=wave, depth=depth + 1, previous=intermediate, seed=vectors, tensor=kind)
            raise ModeSweepError(f"At {wave * 1e9:g} nm, {reason}. Check the target index or reduce the sweep step.", accepted=[] if self.previous is None else [self.previous])

        modes, vectors, kind = advance(wave=wavelength, depth=0, previous=self.previous, seed=self._seed if solver is self._solver else [], tensor=self._tensor)
        self.previous = replace(modes, tracking_confidence=confidence)
        self._solver, self._seed, self._tensor = solver, vectors, kind
        self._pool = self.peak_count
        return self.previous
