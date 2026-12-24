"""Independent checks for bounded and robust inverse design."""

import numpy as np
import pytest
import OptiFEM as fem


def test_complex_shape_gradient():
    """Differentiate the complex response of a nonsymmetric two-port system."""
    design = np.array([0.75, 0.4])
    source = np.array([1.0, 0.2j])
    target = np.array([0.1, 0.4j])

    def evaluate(parameters):
        """Use one adjoint solve for both real parameters."""
        x, y = parameters
        matrix = np.array([[x + 2j, y], [0.5j, 1 - y * 1j]])
        state = np.linalg.solve(matrix, source)
        error = state - target
        partial = np.array([[state[0], state[1]], [0, -1j * state[1]]])
        gradient = fem.adjoint_gradient(state_gradient=2 * error, solve_adjoint=lambda g: np.linalg.solve(matrix.conj().T, g), residual_pullback=lambda dual: partial.conj().T @ dual, direct=0.02 * parameters)
        return np.vdot(error, error).real + 0.01 * (parameters @ parameters), gradient

    value, gradient = evaluate(design)
    steps = np.eye(2) * 1e-5
    finite = [(evaluate(design + h)[0] - evaluate(design - h)[0]) / 2e-5 for h in steps]
    np.testing.assert_allclose(gradient, finite, rtol=1e-7, atol=1e-10)
    result = fem.optimize_design(evaluate=evaluate, initial=design, bounds=[[0.1, 2.0], [0, 2.0]])
    assert result.objectives[-1] < value and np.all(np.diff(result.objectives) < 0)


def test_tolerance_corner():
    """A one-sided 0.2 fabrication shift moves the minimax center by 0.1."""
    result = fem.optimize_design(evaluate=lambda p: ((p[0] - 0.6) ** 2, 2 * (p - 0.6)), initial=[0.25], bounds=[[0, 1]], offsets=[[0.2]])
    assert result.parameters[0] == pytest.approx(0.5, abs=1e-6)
    assert result.objectives[-1] == pytest.approx(0.01, abs=1e-7)
    assert result.evaluations >= 2 * len(result.objectives)
    with pytest.raises(ValueError, match="bounds"):
        fem.optimize_design(evaluate=None, initial=[0.9], bounds=[[0, 1]], offsets=[[0.2]])


def test_bounded_design():
    """The best feasible point can be on a bound across disparate units."""
    scale = np.array([1e-6, 1e3])
    target = np.array([0.7, 1.4])
    result = fem.optimize_design(evaluate=lambda p: (np.sum((p / scale - target) ** 2), 2 * (p / scale - target) / scale), initial=scale * 0.2, bounds=[[0, 1e-6], [0, 1000]])
    np.testing.assert_allclose(result.parameters / scale, [0.7, 1.0], atol=1e-7)
    assert result.status == "projected gradient"
    with pytest.raises(ValueError, match="loss"):
        fem.optimize_design(evaluate=lambda p: (np.nan, p), initial=[0.5], bounds=[[0, 1]])


@pytest.mark.parametrize("dimension", [2, 3])
def test_shape_velocity(dimension):
    """Deform an asymmetric mesh and compare against assembled residual differences."""
    space = (fem.rectangle_mesh if dimension == 2 else fem.box_mesh)(size=[1.0, 0.7, 1.2][:dimension], shape=[3] * dimension)
    rng = np.random.default_rng(16)
    state = rng.normal(size=len(space.points)) + 1j * rng.normal(size=len(space.points))
    dual = rng.normal(size=len(state)) + 1j * rng.normal(size=len(state))
    velocity = rng.normal(size=space.points.shape)
    k = rng.uniform(0.5, 2.0, len(space.cells))
    gradient = fem.shape_gradient(space=space, state=state, adjoint=dual, diffusion=k, reaction=0.7, source=1.3)
    np.testing.assert_allclose(gradient.sum(0), 0, atol=1e-10)
    samples = []
    for step in (1e-6, -1e-6):
        moved = fem.FunctionSpace(points=space.points + velocity * step, cells=space.cells)
        residual = moved.integral_weights(coefficient=1.3) - moved.stiffness(coefficient=k) @ state - moved.mass(coefficient=0.7) @ state
        samples.append(np.vdot(dual, residual).real)
    assert np.sum(velocity * gradient) == pytest.approx((samples[0] - samples[1]) / 2e-6, rel=1e-7)
