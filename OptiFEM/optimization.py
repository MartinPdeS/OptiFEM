"""Bounded inverse design and implicit differentiation of discrete equations."""

from dataclasses import dataclass
import numpy as np
from .core.arrays import _real


def adjoint_gradient(*, state_gradient, solve_adjoint, residual_pullback, direct) -> np.ndarray:
    """Differentiate a real objective for F(u, p) = 0 with real parameters.

    Parameters
    ----------
    state_gradient : array_like
        State derivative g (N,) defined by dJ = Re(gᴴ du) at fixed p.
    solve_adjoint : callable
        Return the solution of F_uᴴ lambda = g. Use the complete Jacobian,
        including boundary conditions. Complex systems must be complex-linear
        in du or written as a real block system.
    residual_pullback : callable
        Map lambda to F_pᴴ lambda, shape (P,). This can be an elementwise
        contraction, avoiding storage of one global operator per parameter.
    direct : array_like
        Explicit real objective derivatives at fixed state (P,).

    Returns
    -------
    ndarray
        Total derivatives (P,) in objective units per parameter unit.
    """
    state = np.asarray(state_gradient)
    explicit = np.asarray(direct)
    if state.ndim != 1 or explicit.ndim != 1 or not state.size or not explicit.size or np.iscomplexobj(explicit) or not np.isfinite(state).all() or not np.isfinite(explicit).all():
        raise ValueError("Provide finite state and real design derivatives.")
    dual = np.asarray(solve_adjoint(state))
    if dual.shape != state.shape or not np.isfinite(dual).all():
        raise ValueError("Invalid adjoint solution.")
    derivative = np.asarray(residual_pullback(dual))
    if derivative.shape != explicit.shape or not np.isfinite(derivative).all():
        raise ValueError("Invalid parameter pullback.")
    return explicit.astype(float) - derivative.real


@dataclass(frozen=True)
class DesignResult:
    """Accepted inverse-design solution.

    Attributes
    ----------
    parameters, gradient : ndarray
        Final nominal design and derivative in original units (P,).
    objectives : ndarray
        Worst sampled objective at each accepted step, including initial.
    cases : ndarray
        Values at final perturbed designs (S,).
    evaluations : int
        Number of individual value-and-gradient evaluations.
    status : str
        Termination reason. A stalled line search does not imply convergence.
    """

    parameters: np.ndarray
    gradient: np.ndarray
    objectives: np.ndarray
    cases: np.ndarray
    evaluations: int
    status: str


def optimize_design(*, evaluate, initial, bounds, offsets=None, iterations=30, tolerance=1e-7, memory=8) -> DesignResult:
    """Minimize the worst sampled loss by projected limited-memory BFGS.

    Parameters
    ----------
    evaluate : callable
        Given one real design vector, return a real loss and its gradient
        (P,). Use negative utility to maximize or squared error for a target.
    initial, bounds : array_like
        Nominal parameters (P,) and physical lower and upper limits (P, 2).
    offsets : array_like, optional
        Additive fabrication errors (S, P) in parameter units. The nominal
        case is always included. Bounds apply to every perturbed design.
    iterations, memory : int
        Maximum accepted steps and retained curvature pairs.
    tolerance : float
        Infinity-norm tolerance for the projected gradient in normalized
        box coordinates. At ties the first worst scenario supplies the
        gradient. Nonsmooth corners can cause early line-search termination.

    Returns
    -------
    DesignResult
        Local design with monotone worst-case loss history.
    """
    if any(np.iscomplexobj(v) for v in (initial, bounds, offsets)):
        raise ValueError("Use real design inputs.")
    start = np.asarray(initial, float)
    limits = np.asarray(bounds, float)
    errors = np.empty((0, start.size)) if offsets is None else np.asarray(offsets, float)
    if start.ndim != 1 or not start.size or limits.shape != (start.size, 2) or errors.ndim != 2 or errors.shape[1] != start.size or not all(np.isfinite(v).all() for v in (start, limits, errors)):
        raise ValueError("Check finite parameters, bounds and scenario offsets.")
    if type(iterations) is not int or iterations < 1 or type(memory) is not int or memory < 1 or not 0 < tolerance < np.inf:
        raise ValueError("Choose positive iteration, memory and tolerance settings.")
    scenarios = np.vstack((np.zeros_like(start), errors[np.any(errors != 0, axis=1)]))
    low = limits[:, 0] - scenarios.min(axis=0)
    high = limits[:, 1] - scenarios.max(axis=0)
    width = high - low
    if np.any(width <= 0) or not np.isfinite(width).all() or np.any((start < low) | (start > high)):
        raise ValueError("Every initial fabrication scenario must fit inside the bounds.")
    evaluations = 0

    def assess(normalized):
        """Evaluate every scenario before accepting a nominal design."""
        nonlocal evaluations
        losses = []
        worst = -np.inf
        for offset in scenarios:
            cost, derivative = evaluate(low + normalized * width + offset)
            evaluations += 1
            gradient = np.asarray(derivative)
            if np.ndim(cost) or np.iscomplexobj(cost) or not np.isfinite(cost) or gradient.shape != start.shape or np.iscomplexobj(gradient) or not np.isfinite(gradient).all():
                raise ValueError("Return a finite real loss and a matching real gradient.")
            losses.append(float(cost))
            if cost > worst:
                worst = float(cost)
                active = gradient * width
        return worst, active, np.array(losses)

    position = (start - low) / width
    cost, gradient, cases = assess(position)
    history = [cost]
    pairs = []
    status = "iteration limit"
    for _ in range(iterations):
        projected = np.clip(position - gradient, 0, 1) - position
        if np.max(abs(projected)) <= tolerance:
            status = "projected gradient"
            break
        direction = gradient.copy()
        coefficients = []
        for step, delta, rho in reversed(pairs):
            coefficient = rho * (step @ direction)
            direction -= coefficient * delta
            coefficients.append(coefficient)
        if pairs:
            direction *= (pairs[-1][0] @ pairs[-1][1]) / (pairs[-1][1] @ pairs[-1][1])
        for (step, delta, rho), coefficient in zip(pairs, reversed(coefficients)):
            direction += step * (coefficient - rho * (delta @ direction))
        direction = np.clip(position - direction, 0, 1) - position
        if gradient @ direction >= 0:
            direction = projected
        for trial in range(24):
            candidate = np.clip(position + direction * 0.5**trial, 0, 1)
            step = candidate - position
            next_cost, next_gradient, next_cases = assess(candidate)
            if next_cost < cost and next_cost <= cost + 1e-4 * (gradient @ step):
                break
        else:
            status = "line search stalled"
            break
        delta = next_gradient - gradient
        curvature = step @ delta
        if curvature > 1e-12 * np.linalg.norm(step) * np.linalg.norm(delta):
            pairs.append((step, delta, 1 / curvature))
            pairs = pairs[-memory:]
        position, cost, gradient, cases = candidate, next_cost, next_gradient, next_cases
        history.append(cost)
    return DesignResult(low + width * position, gradient / width, np.array(history), cases, evaluations, status)


def shape_gradient(*, space, state, adjoint, diffusion=1.0, reaction=0.0, source=0.0) -> np.ndarray:
    """Differentiate the scalar P1 volume residual with respect to mesh nodes.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangle or tetrahedron mesh with points in metres.
    state, adjoint : array_like
        Primal and adjoint coefficients (N,). Constrained adjoint entries
        must be zero for prescribed, coordinate-independent values.
    diffusion, reaction, source : scalar or array_like
        Isotropic cell coefficients (T,) in consistent SI units, transported
        with the mesh. The residual is (K + M) u - b.

    Returns
    -------
    ndarray
        Real nodal contribution (N, d) to the objective gradient per metre,
        equal to minus the real adjoint contraction of the residual derivative.
        Add explicit objective, boundary and material derivatives separately.
        Connectivity must remain fixed.
    """
    if space.order != 1:
        raise ValueError("Shape derivatives require linear elements.")
    cells = space.cells
    count, local = cells.shape
    primal, dual = np.asarray(state), np.asarray(adjoint).conj()
    if any(v.shape != (len(space.points),) or not np.isfinite(v).all() for v in (primal, dual)):
        raise ValueError("Supply finite nodal state and adjoint vectors.")
    k, r, b = [np.broadcast_to(v, (count,)) for v in (diffusion, reaction, source)]
    if not all(np.isfinite(v).all() for v in (k, r, b)):
        raise ValueError("Use finite cell coefficients.")
    xyz = space.points[cells]
    gradients = np.linalg.inv(xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1)
    gradients = np.concatenate((-gradients.sum(axis=1, keepdims=True), gradients), axis=1)
    u = primal[cells]
    v = dual[cells]
    gu = np.einsum("ti,tij->tj", u, gradients)
    gv = np.einsum("ti,tij->tj", v, gradients)
    # The Jacobian determinant multiplies all volume terms. The two
    # transformed gradients also contribute inverse-transpose derivatives.
    mass = (u.sum(1) * v.sum(1) + (u * v).sum(1)) / (local * (local + 1))
    density = b * v.mean(1) - r * mass - k * (gu * gv).sum(1)
    tensor = density[:, None, None] * np.eye(local - 1) + k[:, None, None] * (gu[:, :, None] * gv[:, None, :] + gv[:, :, None] * gu[:, None, :])
    contributions = np.einsum("tij,tkj,t->tki", tensor.real, gradients, space.measures)
    result = np.zeros_like(space.points)
    np.add.at(result, cells, contributions)
    return result


def robust_front(*, losses, constraints=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank sampled designs by componentwise worst-case loss and feasibility.

    Parameters
    ----------
    losses : array_like, shape (designs, scenarios, objectives)
        Finite real values to minimize. Include nominal and perturbed cases.
    constraints : array_like, optional
        Signed violations (designs, scenarios, constraints). Positive means
        infeasible. Each scenario must satisfy all constraints.

    Returns
    -------
    tuple
        Indices of all feasible nondominated designs, worst loss per design
        and objective, and the scenario index attaining each maximum.
        Equal candidates are retained. The front covers only sampled designs.
    """
    values = _real(values=losses, name="losses")
    if values.ndim != 3 or not all(values.shape):
        raise ValueError("Supply designs by scenarios by objectives.")
    valid = np.ones(len(values), bool)
    if constraints is not None:
        limits = _real(values=constraints, name="constraints")
        if limits.ndim != 3 or limits.shape[:2] != values.shape[:2] or not limits.shape[2]:
            raise ValueError("Constraint scenarios must match losses.")
        valid = np.all(limits <= 0, axis=(1, 2))
    worst = values.max(axis=1)
    for index in np.flatnonzero(valid):
        if valid[index]:
            valid &= ~(np.all(worst >= worst[index], axis=1) & np.any(worst > worst[index], axis=1))
    return np.flatnonzero(valid), worst, values.argmax(axis=1)
