"""Steady diffusion and scalar waveguide problems in SI units."""

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from . import _native
from .backends import select_backend, BatchedCG
from .space import FunctionSpace, SparseMatrix
from .core.arrays import _magnitude, _coefficient, _real, _workers
from ._native import ConvergenceError


class DiffusionSolver:
    """Prepare a steady diffusion operator once for multiple illuminations.

    Parameters
    ----------
    space : FunctionSpace
        Tetrahedral mesh in meters. Every connected component must have
        some absorption or leakage.
    diffusion : float or (T,) array
        Positive diffusion length in meters per cell.
    absorption : float or (T,) array
        Nonnegative absorption in inverse meters per cell.
    leakage : float or (F,) array
        Nonnegative dimensionless coefficient in boundary_facets order.
    method : {"direct", "cg"}
        Sparse LDLᵀ or conjugate gradients.
    preconditioner : {"auto", "none", "jacobi", "incomplete_cholesky", "amg"}
        Auto chooses Jacobi for CG and no preconditioner for direct solves.
    rtol : float
        CG stopping tolerance on the relative Euclidean residual.
    max_iterations : int, optional
        CG limit per source column. Defaults to the larger of 100 or
        the number of nodes. Failure to converge raises RuntimeError.
    workers : int
        Maximum native assembly and CPU CG source threads, from 1 to 64.
    backend : str
        cpu, auto, metal or cuda. GPU requires CG with Jacobi or no preconditioner.
    precision : str
        float64, mixed (FP32 corrections) or float32. Metal requires mixed or float32.

    Notes
    -----
    Material and boundary coefficients are fixed at construction. Build a
    new instance after a change. The solver reuses its factorization or
    preconditioner across source columns and subsequent solves.
    """

    def __init__(
        self,
        *,
        space: FunctionSpace,
        diffusion: ArrayLike,
        absorption: ArrayLike,
        leakage: ArrayLike,
        method: str = "direct",
        preconditioner: str = "auto",
        rtol: float = 1e-10,
        max_iterations: int | None = None,
        workers: int = 1,
        backend: str = "cpu",
        precision: str = "float64",
    ) -> None:
        diffusion = _magnitude(diffusion, "m")
        absorption = _magnitude(absorption, "1/m")
        leakage = _magnitude(leakage, "dimensionless")
        if space.points.shape[1] != 3:
            raise ValueError("Diffusion requires a 3D space")
        diffusion = _coefficient(values=diffusion, count=len(space.cells), name="diffusion")
        absorption = _coefficient(values=absorption, count=len(space.cells), name="absorption")
        leakage = _coefficient(values=leakage, count=len(space.boundary_facets), name="leakage")
        self._mesh = space
        self._diffusion, self._absorption, self._leakage = diffusion.copy(), absorption.copy(), leakage.copy()
        self._sizes = (len(space.boundary_facets), len(space.cells))
        if max_iterations is not None and (isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or not 1 <= max_iterations <= np.iinfo(np.int32).max):
            raise ValueError("max_iterations must be a positive 32-bit integer")
        tolerance = _real(values=rtol, name="rtol")
        if tolerance.ndim or not 0 < tolerance.item() < 1:
            raise ValueError("rtol must be a scalar between zero and one")
        self._options = dict(method=method, preconditioner=preconditioner, rtol=tolerance.item(), max_iterations=max_iterations, workers=workers, backend=backend, precision=precision)
        self.backend = select_backend(backend=backend, precision=precision, size=len(space.points), compatible=method == "cg" and preconditioner in ("auto", "none", "jacobi"))
        self.precision = precision
        self._solver = _native.DiffusionSolver(space._space, diffusion, absorption, leakage, method, preconditioner, tolerance.item(), max_iterations or 0, _workers(workers=workers))
        self._device = None
        if self.backend != "cpu" or precision != "float64":
            self._device = BatchedCG(matrix=SparseMatrix(operator=self._solver.matrix()), backend=self.backend, precision=precision, preconditioner=preconditioner)
        self._iterations = ()
        self._residuals = ()

    @property
    def iterations(self) -> tuple[int, ...]:
        """CG iterations per column of the last successful solve, empty for direct."""
        return self._iterations

    @property
    def relative_residuals(self) -> tuple[float, ...]:
        """Recomputed relative CG residual norms, zero for zero loads."""
        return self._residuals

    def solve(
        self,
        *,
        boundary_source: ArrayLike | None = None,
        volume_source: ArrayLike | None = None,
    ) -> np.ndarray:
        """Solve one source or a batch, with one column per illumination.

        Parameters
        ----------
        boundary_source : float or (F,) or (F, S) array, optional
            Right side of the Robin condition in W/m².
        volume_source : float or (T,) or (T, S) array, optional
            Internal power density in W/m³. A single source of either kind
            is shared across all columns of the other kind.

        Returns
        -------
        ndarray, shape (N,) or (N, S)
            Nodal fluence rate in W/m². A matrix input retains its column axis.
        """
        boundary_source = _magnitude(boundary_source, "W/m**2")
        volume_source = _magnitude(volume_source, "W/m**3")
        sources = []
        matrix_input = False
        for name, source, size in zip(("boundary_source", "volume_source"), (boundary_source, volume_source), self._sizes):
            if source is None:
                sources.append(np.empty((0, 0)))
                continue
            values = _real(values=source, name=name)
            if values.ndim == 2:
                if values.shape[0] != size or values.shape[1] == 0:
                    raise ValueError(f"{name} requires shape ({size}, S) with S >= 1")
                matrix_input = True
            else:
                values = _coefficient(values=values, count=size, name=name)[:, None]
            sources.append(values)
        if self._device is None:
            result, iterations, residuals = self._solver.solve_with_info(*sources)
        else:
            loads = self._solver.load(*sources)
            result, iterations, residuals = self._device.solve(loads=loads, guess=None, rtol=self._options["rtol"], limit=self._options["max_iterations"] or max(len(loads), 100))
        self._iterations = tuple(iterations.tolist())
        self._residuals = tuple(residuals.tolist())
        return result if matrix_input else result[:, 0]

    def solve_adaptive(
        self,
        *,
        boundary_source: ArrayLike | None = None,
        volume_source: ArrayLike | None = None,
        detector_weight: ArrayLike | None = None,
        tolerance: float = 1e-3,
        max_iterations: int = 5,
        fraction: float = 0.5,
    ) -> "AdaptiveResult":
        """Refine a single illumination using cell and normal flux residuals.

        Parameters
        ----------
        boundary_source, volume_source : float or ndarray, optional
            Piecewise constant illumination in W/m² per exterior facet and
            internal source in W/m³ per cell on the initial mesh.
        detector_weight : array_like, optional
            Nonzero dimensionless boundary weights, scalar or one per facet.
            Mark using the product of primal and detector residual magnitudes.
            Stopping and reported estimates still use the primal field alone.
        tolerance : float
            Target relative residual indicator, not a certified error bound.
        max_iterations : int
            Maximum number of solves, including the original mesh.
        fraction : float
            Fraction of total squared indicator to mark per step in (0, 1].

        Returns
        -------
        AdaptiveResult
            Final mesh, fluence in W/m² and convergence history. The original
            solver and its coefficient snapshots remain reusable.
        """
        boundary_source = _magnitude(boundary_source, "W/m**2")
        volume_source = _magnitude(volume_source, "W/m**3")
        if self._mesh.order != 1:
            raise ValueError("Adaptive refinement requires linear tetrahedra. Refine first, then call quadratic().")
        if boundary_source is None and volume_source is None:
            raise ValueError("Supply at least one source")
        boundary = _coefficient(values=0 if boundary_source is None else boundary_source, count=self._sizes[0], name="boundary_source")
        volume = _coefficient(values=0 if volume_source is None else volume_source, count=self._sizes[1], name="volume_source")
        detector = None
        if detector_weight is not None:
            detector = _coefficient(values=detector_weight, count=self._sizes[0], name="detector_weight")
            if not np.any(detector):
                raise ValueError("Detector weights must not all vanish")
        return _adaptive(
            space=self._mesh,
            detector=detector,
            solver=self,
            diffusion=self._diffusion,
            reaction=self._absorption,
            leakage=self._leakage,
            source=volume,
            boundary=boundary,
            tolerance=tolerance,
            max_iterations=max_iterations,
            fraction=fraction,
        )


@dataclass(frozen=True)
class AdaptiveResult:
    """Final P1 mesh and solution with per-solve convergence diagnostics.

    Attributes
    ----------
    space : FunctionSpace
        Last mesh solved.
    field : ndarray, shape (N,)
        Fluence in W/m² or a mass-normalized scalar mode.
    estimates : tuple of float
        Dimensionless relative residual indicators.
    cell_counts : tuple of int
        Number of cells at each solve.
    converged : bool
        Whether the final indicator met the requested tolerance.
    effective_indices : tuple of float
        Fundamental effective index at each solve, empty for diffusion.
    """

    space: FunctionSpace
    field: np.ndarray
    estimates: tuple[float, ...]
    cell_counts: tuple[int, ...]
    converged: bool
    effective_indices: tuple[float, ...]


def solve_mode_adaptive(
    *,
    space: FunctionSpace,
    wavelength: float,
    refractive_index: ArrayLike,
    tolerance: float = 1e-3,
    max_iterations: int = 5,
    fraction: float = 0.5,
    workers: int = 1,
) -> AdaptiveResult:
    """Adapt linear triangles for the fundamental scalar mode.

    Parameters
    ----------
    space : FunctionSpace
        Initial linear triangular mesh in meters. Curved interfaces retain
        the initial polygonal approximation during refinement.
    wavelength : float
        Vacuum wavelength in meters.
    refractive_index : float or ndarray, shape (T,)
        Piecewise constant index on the initial mesh.
    tolerance : float
        Target dimensionless residual indicator.
    max_iterations : int
        Maximum number of eigensolves.
    fraction : float
        Fraction of squared residual to mark in (0, 1].
    workers : int
        Maximum threads for assembly at every refinement step.

    Returns
    -------
    AdaptiveResult
        Last mode and mesh, effective indices and residual history.
    """
    wavelength = _magnitude(wavelength, "m")
    refractive_index = _magnitude(refractive_index, "dimensionless")
    if space.order != 1 or space.points.shape[1] != 2:
        raise ValueError("Adaptive modes require linear triangles")
    index = _coefficient(values=refractive_index, count=len(space.cells), name="refractive_index")
    return _adaptive(
        space=space,
        wavelength=wavelength,
        index=index,
        workers=workers,
        tolerance=tolerance,
        max_iterations=max_iterations,
        fraction=fraction,
    )


def _adaptive(
    *,
    space,
    tolerance,
    max_iterations,
    fraction,
    solver=None,
    diffusion=None,
    reaction=None,
    leakage=None,
    source=None,
    boundary=None,
    detector=None,
    wavelength=None,
    index=None,
    workers=1,
) -> AdaptiveResult:
    """Mark a minimal prefix of cells ranked by squared residual and transfer data."""
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1 or not np.isfinite(tolerance) or tolerance < 0 or not 0 < fraction <= 1:
        raise ValueError("Invalid adaptive controls")
    estimates, counts, indices = [], [], []
    for iteration in range(max_iterations):
        if index is None:
            if iteration:
                solver = DiffusionSolver(space=space, diffusion=diffusion, absorption=reaction, leakage=leakage, **solver._options)
            field = solver.solve(boundary_source=boundary, volume_source=source)
        else:
            modes, fields = solve_modes(space=space, wavelength=wavelength, refractive_index=index, workers=workers)
            field = fields[:, 0]
            indices.append(float(modes[0]))
            reaction = (2 * np.pi / wavelength) ** 2 * (modes[0] ** 2 - index**2)
            diffusion = np.ones(len(index))
            source = np.zeros(len(index))
            leakage = boundary = np.zeros(len(space.boundary_facets))
        squared, energy = space._space.indicators(field, diffusion, reaction, source, leakage, boundary)
        total = float(squared.sum())
        estimate = float(np.sqrt(total / max(float(energy), np.finfo(float).tiny)))
        estimates.append(estimate)
        counts.append(len(space.cells))
        if estimate <= tolerance or iteration + 1 == max_iterations:
            break
        if detector is not None:
            dual = solver.solve(boundary_source=detector)
            dual_squared, _ = space._space.indicators(dual, diffusion, reaction, np.zeros_like(source), leakage, detector)
            joint = np.sqrt(squared) * np.sqrt(dual_squared)
            if joint.sum() > 0:
                squared, total = joint, joint.sum()
        ranked = np.argsort(-squared, kind="stable")
        count = 1 + np.searchsorted(np.cumsum(squared[ranked]), fraction * total)
        space = space.refine(marked=ranked[:count])
        if index is None:
            diffusion, reaction, source = (values[space.parent_cells] for values in (diffusion, reaction, source))
            if detector is not None:
                detector = detector[space.parent_facets]
            leakage, boundary = (values[space.parent_facets] for values in (leakage, boundary))
        else:
            index = index[space.parent_cells]
    return AdaptiveResult(space, field, tuple(estimates), tuple(counts), estimate <= tolerance, tuple(indices))


def solve_diffusion(
    *,
    space: FunctionSpace,
    diffusion: ArrayLike,
    absorption: ArrayLike,
    leakage: ArrayLike,
    method: str = "direct",
    preconditioner: str = "auto",
    rtol: float = 1e-10,
    max_iterations: int | None = None,
    workers: int = 1,
    backend: str = "cpu",
    precision: str = "float64",
    boundary_source: ArrayLike | None = None,
    volume_source: ArrayLike | None = None,
) -> np.ndarray:
    """Solve steady diffusion with Robin illumination on the exterior.

    Parameters
    ----------
    space : FunctionSpace
        Connected tetrahedral mesh in meters.
    diffusion : float or (T,) array
        Positive diffusion length in meters.
    absorption : float or (T,) array
        Nonnegative absorption in inverse meters.
    leakage : float or (F,) array
        Nonnegative dimensionless Robin coefficient in boundary_facets order.
    method : {"direct", "cg"}
        Sparse LDLᵀ or conjugate gradients.
    preconditioner : {"auto", "none", "jacobi", "incomplete_cholesky", "amg"}
        Auto chooses Jacobi for CG and no preconditioner for direct solves.
    rtol : float
        CG stopping tolerance on the relative Euclidean residual.
    max_iterations : int, optional
        CG limit per source column. Defaults to the larger of 100 or
        the number of nodes. Failure to converge raises RuntimeError.
    workers : int
        Maximum native assembly and CPU CG source threads, from 1 to 64.
    backend : str
        cpu, auto, metal or cuda. GPU requires CG with Jacobi or no preconditioner.
    precision : str
        float64, mixed (FP32 corrections) or float32. Metal requires mixed or float32.
    boundary_source : float or (F,) or (F, S) array, optional
        Right side of D du/dn + leakage * u = boundary_source, in W/m².
        Include any optical coupling factor before calling this function.
    volume_source : float or (T,) or (T, S) array, optional
        Internal power density in W/m³. Supply at least one source.

    Returns
    -------
    ndarray, shape (N,) or (N, S)
        Nodal fluence rate in W/m².
    """
    solver = DiffusionSolver(space=space, diffusion=diffusion, absorption=absorption, leakage=leakage, method=method, preconditioner=preconditioner, rtol=rtol, max_iterations=max_iterations, workers=workers, backend=backend, precision=precision)
    return solver.solve(boundary_source=boundary_source, volume_source=volume_source)


def solve_modes(
    *,
    space: FunctionSpace,
    wavelength: float,
    refractive_index: ArrayLike,
    count: int = 1,
    workers: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve the scalar Helmholtz problem with zero field on the outer boundary.

    Parameters
    ----------
    space : FunctionSpace
        Two-dimensional cross-section in meters.
    wavelength : float
        Positive vacuum wavelength in meters.
    refractive_index : float or (T,) array
        Positive real index in each triangle.
    count : int
        Number of largest propagation eigenvalues. Must be less than the
        number of interior nodes.
    workers : int
        Maximum threads for the two interior matrices, from 1 to 64.

    Returns
    -------
    effective_indices : ndarray, shape (count,)
        Descending beta / k0. Finite-box radiation modes can be included.
    fields : ndarray, shape (N, count)
        Real, mass-normalized nodal fields, one column per mode.
    """
    wavelength = _magnitude(wavelength, "m")
    refractive_index = _magnitude(refractive_index, "dimensionless")
    if space.points.shape[1] != 2:
        raise ValueError("Scalar modes require a 2D space")
    wavelength = _real(values=wavelength, name="wavelength")
    index = _coefficient(values=refractive_index, count=len(space.cells), name="refractive_index")
    if wavelength.ndim or wavelength <= 0 or np.any(index <= 0):
        raise ValueError("Require positive scalar wavelength and positive refractive indices")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError("count must be a positive integer")
    return space._space.modes(float(wavelength), index, count, _workers(workers=workers))


def solve_kerr_mode(*, space: FunctionSpace, wavelength: float, refractive_index: ArrayLike, nonlinear_index: ArrayLike, power: float, tolerance: float = 1e-9, iterations: int = 60, relaxation: float = 0.5) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Iterate the fundamental scalar mode with a local Kerr index shift.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangular cross section in metres.
    wavelength : float
        Vacuum wavelength in metres.
    refractive_index, nonlinear_index : array_like
        Linear index and Kerr coefficient in m²/W, scalar or per triangle.
    power : float
        Nonnegative guided power in W. Scalar intensity is power times
        the squared mass-normalized field. Polarization effects are excluded.
    tolerance : float
        Maximum absolute index defect at convergence.
    iterations : int
        Maximum mode solves.
    relaxation : float
        Fraction of the updated index applied per step in (0,1].

    Returns
    -------
    tuple
        Effective index, real nodal mode, cell indices and defect history.
    """
    wavelength = _magnitude(wavelength, "m")
    refractive_index = _magnitude(refractive_index, "dimensionless")
    nonlinear_index = _magnitude(nonlinear_index, "m**2/W")
    power = _magnitude(power, "W")
    if space.points.shape[1] != 2 or space.cells.shape[1] != 3:
        raise ValueError("Kerr modes require linear triangles")
    if not np.all(np.isfinite([power, tolerance, relaxation])) or power < 0 or tolerance <= 0 or not 0 < relaxation <= 1 or type(iterations) is not int or iterations < 1:
        raise ValueError("Invalid Kerr power or iteration settings")
    linear = _coefficient(values=refractive_index, count=len(space.cells), name="refractive_index")
    nonlinear = _coefficient(values=nonlinear_index, count=len(space.cells), name="nonlinear_index")
    index = linear.copy()
    history = []
    for _ in range(iterations):
        effective, modes = solve_modes(space=space, wavelength=wavelength, refractive_index=index)
        mode = modes[:, 0]
        if not np.isfinite(effective[0]) or effective[0] <= 0:
            raise ValueError("Expected a propagating mode")
        local = mode[space.cells]
        # Exact triangle mean of the squared linear interpolant.
        intensity = power * (np.sum(local**2, axis=1) + np.sum(local, axis=1) ** 2) / 12
        shift = linear + nonlinear * intensity - index
        history.append(float(np.max(abs(shift))))
        if history[-1] <= tolerance:
            return float(effective[0]), mode, index, np.asarray(history)
        index += relaxation * shift
    raise ConvergenceError("Kerr mode did not reach the requested index tolerance")
