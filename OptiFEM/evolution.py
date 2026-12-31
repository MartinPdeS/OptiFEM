"""Stationary and first-order transient systems on assembled finite element spaces."""

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from .mixed import ConstrainedSystem
from .space import SparseMatrix
from .core.arrays import _magnitude, _real


@dataclass(frozen=True)
class PDEState:
    """Converged solution of one stationary problem or implicit time step.

    Attributes
    ----------
    time : float
        Evaluation time in seconds.
    values : numpy.ndarray
        Nodal unknowns of shape (N,) in the operator's ordering.
    residual : numpy.ndarray
        Full discrete balance of shape (N,), including reactions at fixed nodes.
        For Crank–Nicolson this is the balance averaged over the step.
    norms : tuple of float
        Free residual norms before iteration and after each accepted update.
    damping : tuple of float
        Step lengths accepted by the line search, one per correction.
    """

    time: float
    values: np.ndarray
    residual: np.ndarray
    norms: tuple[float, ...]
    damping: tuple[float, ...]


class PDEProblem:
    """Solve M du/dt + K u + N(u,t) = f(t) with prescribed nodal values.

    Parameters
    ----------
    operator : SparseMatrix
        Constant real spatial operator K of shape (N, N). Mixed fields
        use the ordering supplied by MixedSpace or SparseMatrix.from_blocks.
    mass : SparseMatrix, optional
        Constant real capacity matrix M of shape (N, N), required for time steps.
    load : array_like or callable, optional
        Assembled right-hand side of shape (N,) or load(time=t). A scalar
        broadcasts to all equations. Use consistent SI units throughout.
    nonlinear, jacobian : callable, optional
        Provide both or neither. Both receive keyword arguments values (N,)
        and time in seconds. Return the assembled nonlinear residual N and
        its sparse derivative with respect to the state, excluding K and M.
    dofs : array_like
        Distinct indices with prescribed values.
    values : array_like or callable
        Scalar or one value per prescribed index, optionally values(time=t).
    solver : mapping, optional
        Options for ConstrainedSystem, including method and preconditioner.
    rtol, atol : float
        Free residual tolerances relative to the starting norm and absolute
        in assembled equation units. Scale mixed equations consistently.
        At machine precision, a componentwise roundoff check also
        accepts negligible corrections with negligible backward error.
    max_iterations : int
        Maximum Newton corrections per solve or step.
    """

    def __init__(
        self,
        *,
        operator: SparseMatrix,
        mass: SparseMatrix | None = None,
        load: ArrayLike | Callable = 0,
        nonlinear: Callable | None = None,
        jacobian: Callable | None = None,
        dofs: ArrayLike = (),
        values: ArrayLike | Callable = 0,
        solver: Mapping | None = None,
        rtol: float = 1e-8,
        atol: float = 0,
        max_iterations: int = 30,
    ):
        if not isinstance(operator, SparseMatrix) or operator.dtype.kind != "f":
            raise ValueError("Expected a real sparse operator")
        self.size = operator.shape[0]
        self.operator = operator
        self.mass = None if mass is None else self._matrix(matrix=mass)
        if (nonlinear is None) != (jacobian is None) or (nonlinear is not None and not (callable(nonlinear) and callable(jacobian))):
            raise ValueError("Supply both nonlinear and jacobian callbacks")
        self.nonlinear = nonlinear
        self.jacobian = jacobian
        fixed = np.asarray(dofs)
        if fixed.ndim != 1 or (fixed.size and fixed.dtype.kind not in "iu") or np.any(fixed < 0) or np.any(fixed >= self.size) or len(np.unique(fixed)) != len(fixed):
            raise ValueError("Expected distinct in-range prescribed indices")
        self.dofs = fixed.astype(np.intp)
        self.free = np.ones(self.size, dtype=bool)
        self.free[self.dofs] = False
        self.load = load
        self.values = values
        self.solver = dict(solver or {})
        if self.solver.keys() & {"matrix", "values", "dofs", "masters", "weights"}:
            raise ValueError("Use dofs and values for prescribed data")
        if not 0 < rtol < 1 or not np.isfinite(atol) or atol < 0 or isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
            raise ValueError("Invalid Newton tolerances or iteration limit")
        self.rtol, self.atol, self.max_iterations = rtol, atol, max_iterations

    def _matrix(self, *, matrix: SparseMatrix) -> SparseMatrix:
        """Check compatibility with the spatial operator."""
        if not isinstance(matrix, SparseMatrix) or matrix.shape != self.operator.shape or matrix.dtype.kind != "f":
            raise ValueError("Expected a matching real sparse matrix")
        return matrix

    def _data(self, *, data, size: int, time: float, name: str) -> np.ndarray:
        """Evaluate constant or time-dependent nodal data."""
        vector = _real(values=data(time=time) if callable(data) else data, name=name)
        if vector.shape not in ((), (size,)):
            raise ValueError(f"{name} must be scalar or have shape ({size},)")
        return np.broadcast_to(vector, (size,))

    def _balance(self, *, values: np.ndarray, time: float, load: np.ndarray) -> np.ndarray:
        """Evaluate the spatial balance including external sources."""
        balance = self.operator @ values - load
        if self.nonlinear is not None:
            extra = _real(values=self.nonlinear(values=values, time=time), name="nonlinear residual")
            if extra.shape != values.shape:
                raise ValueError("Expected one nonlinear residual per unknown")
            balance += extra
        return balance

    def _advance(self, *, initial: np.ndarray, time: float, linear: SparseMatrix, prepared: ConstrainedSystem | None, dt: float | None = None, theta: float = 1, previous_balance: np.ndarray | None = None) -> PDEState:
        """Take constrained Newton corrections with residual backtracking."""
        state = initial.copy()
        state[self.dofs] = self._data(data=self.values, size=len(self.dofs), time=time, name="values")
        load = self._data(data=self.load, size=self.size, time=time, name="load")

        def residual(*, trial: np.ndarray) -> np.ndarray:
            result = theta * self._balance(values=trial, time=time, load=load)
            if dt is not None:
                result += (self.mass @ (trial - initial)) / dt
            if previous_balance is not None:
                result += (1 - theta) * previous_balance
            if not np.isfinite(result).all():
                raise FloatingPointError(f"Nonfinite balance at t={time:g}")
            return result

        error = residual(trial=state)
        norms = [float(np.hypot.reduce(error[self.free]))]
        if not np.isfinite(norms[0]):
            raise FloatingPointError(f"Unrepresentable residual norm at t={time:g}")
        threshold = self.atol + self.rtol * norms[0]
        damping = []
        while norms[-1] > threshold:
            if len(damping) == self.max_iterations:
                raise RuntimeError(f"Newton iteration limit at t={time:g}, residual {norms[-1]:.6g}")
            if self.jacobian is not None:
                tangent = self._matrix(matrix=self.jacobian(values=state, time=time))
                prepared = ConstrainedSystem(matrix=linear + theta * tangent, dofs=self.dofs, **self.solver)
            elif prepared is None:
                prepared = ConstrainedSystem(matrix=linear, dofs=self.dofs, **self.solver)
            correction = prepared.solve(rhs=-error).values
            # A steady field can leave a cancellation residual even at the
            # nearest representable solution. Check both update and backward
            # error per equation so a large field cannot hide a smaller one.
            roundoff = 16 * np.finfo(float).eps
            if np.all(np.abs(correction) <= roundoff * np.abs(state)):
                entries, columns, offsets = linear._operator.csr()
                rows = np.repeat(np.arange(self.size), np.diff(offsets))
                scale = np.bincount(rows, weights=np.abs(entries * state[columns]), minlength=self.size)
                if np.all(np.isfinite(scale)) and np.all(np.abs(error[self.free]) <= roundoff * scale[self.free]):
                    break
            step = 1.0
            while step >= 2**-20:
                trial = state + step * correction
                candidate = residual(trial=trial)
                norm = float(np.hypot.reduce(candidate[self.free]))
                if norm <= threshold or norm <= (1 - 1e-4 * step) * norms[-1]:
                    state, error = trial, candidate
                    norms.append(norm)
                    damping.append(step)
                    break
                step *= 0.5
            else:
                raise RuntimeError(f"Newton line search stalled at t={time:g}, residual {norms[-1]:.6g}")
        return PDEState(time=time, values=state, residual=error, norms=tuple(norms), damping=tuple(damping))

    def solve(self, *, initial: ArrayLike = 0, time: float = 0) -> PDEState:
        """Solve the stationary equations with time held fixed.

        Parameters
        ----------
        initial : array_like
            Scalar or initial guess of shape (N,). Fixed entries are imposed.
        time : float
            Time in seconds for the load, constraints and material law.

        Returns
        -------
        PDEState
            Converged fields and diagnostics. The mass term is omitted.
        """
        instant = _real(values=_magnitude(time, "s"), name="time")
        if instant.ndim:
            raise ValueError("Expected scalar time")
        guess = self._data(data=initial, size=self.size, time=float(instant), name="initial")
        return self._advance(initial=guess, time=float(instant), linear=self.operator, prepared=None)

    def integrate(self, *, initial: ArrayLike, times: ArrayLike, theta: float = 1) -> Iterator[PDEState]:
        """Advance on a prescribed grid, retaining only the previous state.

        Parameters
        ----------
        initial : array_like
            Scalar or vector of shape (N,) at times[0]. Prescribed entries
            are overwritten at the initial time and every subsequent time.
        times : array_like
            Strictly increasing finite times in seconds, including the start.
        theta : float
            Use 1 for backward Euler or 0.5 for Crank–Nicolson.

        Yields
        ------
        PDEState
            One result per interval at its right endpoint. Equal consecutive
            linear steps reuse the reduced factorization or preconditioner.
        """
        grid = _real(values=_magnitude(times, "s"), name="times").copy()
        if self.mass is None or grid.ndim != 1 or grid.size < 2 or not np.all(np.diff(grid) > 0) or theta not in (0.5, 1):
            raise ValueError("Require mass, increasing times and theta of 0.5 or 1")
        start = float(grid[0])
        previous = self._data(data=initial, size=self.size, time=start, name="initial").copy()
        previous[self.dofs] = self._data(data=self.values, size=len(self.dofs), time=start, name="values")
        dt = None
        prepared = None
        for end in grid[1:]:
            time = float(end)
            interval = time - start
            if not np.isfinite(interval) or not np.isfinite(1 / interval):
                raise ValueError("Time interval is outside floating-point range")
            if dt is None or abs(interval - dt) > 1e-13 * dt:
                dt = interval
                linear = self.mass * (1 / dt) + theta * self.operator
                if self.jacobian is None:
                    prepared = ConstrainedSystem(matrix=linear, dofs=self.dofs, **self.solver)
            history = None
            if theta != 1:
                history = self._balance(values=previous, time=start, load=self._data(data=self.load, size=self.size, time=start, name="load"))
            result = self._advance(initial=previous, time=time, dt=interval, theta=theta, linear=linear, prepared=prepared, previous_balance=history)
            previous = result.values.copy()
            start = time
            yield result
