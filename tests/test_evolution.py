"""Accuracy and constraint checks for assembled evolution equations."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.fixture
def mesh():
    """Return a small triangular unit square."""
    return fem.rectangle_mesh(size=(1, 1), shape=(5, 4))


@pytest.mark.parametrize("theta, ratio", [(1, 1.8), (0.5, 3.8)])
def test_decay_order(mesh, theta, ratio):
    """The constant mode with unit decay isolates temporal error."""
    mass = mesh.mass()
    problem = fem.PDEProblem(operator=mesh.stiffness() + mass, mass=mass)
    errors = []
    for steps in (8, 16, 32):
        states = list(problem.integrate(initial=1, times=np.linspace(0, 1, steps + 1), theta=theta))
        assert len(states) == steps
        errors.append(np.max(abs(states[-1].values - np.exp(-1))))
    assert np.all(np.array(errors[:-1]) / errors[1:] > ratio)


@pytest.mark.parametrize("theta", [1, 0.5])
def test_moving_boundary(mesh, theta):
    """Include the prescribed derivative in the consistent mass term."""
    mass, stiffness = mesh.mass(), mesh.stiffness()
    x = mesh.points[:, 0]
    fixed = np.flatnonzero(x == 0)
    rate = 1 + x
    initial = np.ones_like(x)
    initial[fixed] = -100
    problem = fem.PDEProblem(operator=stiffness, mass=mass, load=lambda time: mass @ rate + stiffness @ (1 + time * rate), dofs=fixed, values=lambda time: 1 + time)
    for result in problem.integrate(initial=initial, times=[0, 0.1, 0.7, 1], theta=theta):
        np.testing.assert_allclose(result.values, 1 + result.time * rate, atol=1e-12, rtol=0)
        np.testing.assert_allclose(result.residual, 0, atol=1e-12)
    assert np.all(initial[fixed] == -100)


def test_nonlinear_newton(mesh):
    """A small starting value forces backtracking for the cubic reaction."""
    mass = mesh.mass()
    weights = mass @ np.ones(len(mesh.points))
    nodes = np.arange(len(weights))

    def derivative(*, values, time):
        return fem.SparseMatrix.from_coo(size=len(nodes), rows=nodes, columns=nodes, values=3 * weights * values**2)

    law = dict(operator=mesh.stiffness(), mass=mass, nonlinear=lambda values, time: weights * values**3, jacobian=derivative)
    solution = fem.PDEProblem(**law, load=weights).solve(initial=0.1)
    assert solution.damping[0] < 1
    assert np.all(np.diff(solution.norms) < 0)
    np.testing.assert_allclose(solution.values, 1, atol=1e-8)
    with pytest.raises(RuntimeError, match="iteration limit"):
        fem.PDEProblem(**law, load=weights, max_iterations=1).solve(initial=0.1)
    problem = fem.PDEProblem(**law, load=lambda time: weights * (1 + (1 + time) ** 3))
    for state in problem.integrate(initial=1, times=[0, 0.25, 1], theta=0.5):
        np.testing.assert_allclose(state.values, 1 + state.time, rtol=1e-8)


@pytest.mark.parametrize("method", ["gmres", "bicgstab"])
def test_mixed_fields(mesh, method):
    """Compare constrained two-field heat exchange with dense elimination."""
    mass, stiffness = mesh.mass(), mesh.stiffness()
    n = len(mesh.points)
    operator = fem.SparseMatrix.from_blocks(blocks=[[stiffness + mass, -1 * mass], [-1 * mass, stiffness + mass]])
    capacity = fem.SparseMatrix.from_blocks(blocks=[[mass, 0 * mass], [0 * mass, mass]])
    problem = fem.PDEProblem(operator=operator, mass=capacity, dofs=[0], values=1, solver=dict(method=method, preconditioner="block_jacobi", blocks=[n, n]))
    state = next(problem.integrate(initial=0, times=[0, 1]))
    dense = (operator + capacity).toarray()
    reference = np.linalg.solve(dense[1:, 1:], -operator.toarray()[1:, 0])
    np.testing.assert_allclose(state.values[1:], reference, atol=1e-8)
    assert state.values[0] == 1
    assert state.residual[0] > 0
    with pytest.raises(ValueError, match="block widths"):
        fem.ConstrainedSystem(matrix=operator, dofs=[0], method=method, preconditioner="block_jacobi", blocks=[n - 1, n])


def test_reuse(mesh, monkeypatch):
    """Reuse factors across equal steps and isolate user-owned snapshots."""
    calls = []
    factorize = fem.SparseMatrix.factorize

    def counted(self, **options):
        calls.append(self.shape)
        return factorize(self, **options)

    monkeypatch.setattr(fem.SparseMatrix, "factorize", counted)
    problem = fem.PDEProblem(operator=mesh.mass(), mass=mesh.mass())
    states = problem.integrate(initial=1, times=[0, 1, 2, 4])
    next(states).values[:] = 0
    np.testing.assert_allclose(next(states).values, 0.25)
    np.testing.assert_allclose(next(states).values, 1 / 12)
    assert len(calls) == 2


def test_invalid_inputs(mesh):
    """Reject inconsistent laws, invalid grids and malformed sources."""
    mass = mesh.mass()
    with pytest.raises(ValueError, match="jacobian"):
        fem.PDEProblem(operator=mass, nonlinear=lambda values, time: values)
    for times in ([0], [1, 1], [1, 0], [0, np.nan]):
        with pytest.raises(ValueError):
            next(fem.PDEProblem(operator=mass, mass=mass).integrate(initial=1, times=times))
    with pytest.raises(ValueError, match="load"):
        fem.PDEProblem(operator=mass, load=[1, 2]).solve()


def test_stationary_roundoff(mesh):
    """Preserve uniform heat despite cancellation in the stiffness product."""
    problem = fem.PDEProblem(operator=mesh.stiffness(), mass=mesh.mass())
    for state in problem.integrate(initial=1, times=[0, 1, 2]):
        np.testing.assert_allclose(state.values, 1, rtol=0, atol=1e-14)
        assert state.norms[-1] < 1e-14
    tiny = fem.PDEProblem(operator=mesh.mass(), load=mesh.mass() @ np.full(len(mesh.points), 1e-20))
    np.testing.assert_allclose(tiny.solve().values, 1e-20, rtol=1e-10, atol=0)


def test_expression(mesh):
    """Logistic growth has an independent exact constant-mode trajectory."""
    errors = []
    for n in (8, 16, 32):
        problem = fem.reaction_diffusion(mesh=mesh, diffusivity=0.2, reaction="k*u*(field-u)", rates={"k": 1}, fields={"field": np.ones(len(mesh.points))})
        final = list(problem.integrate(initial=0.2, times=np.linspace(0, 1, n + 1), theta=0.5))[-1]
        errors.append(np.max(abs(final.values - 1 / (1 + 4 * np.exp(-1)))))
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.8)
    for law in ["u+t", "u", "u.__class__", "open(1)", "k*u**999", "z*k"]:
        with pytest.raises(ValueError):
            fem.reaction_diffusion(mesh=mesh, diffusivity=0.2, reaction=law, rates={"k": 1})


def test_block_reaction(mesh):
    """A cross reaction conserves the sum and has exponential difference decay."""
    mixed = fem.MixedSpace(space=mesh, fields={"u": 1, "v": 1})
    mass = mixed.assemble(blocks={(name, name): mesh.mass() for name in ("u", "v")})
    operator = mixed.assemble(blocks={(name, name): mesh.stiffness() for name in ("u", "v")})
    problem = fem.reaction_system(mesh=mesh, operator=operator, mass=mass, reactions={"u": "k*(v-u)", "v": "k*(u-v)"}, rates={"k": 0.5})
    initial = np.repeat([1.0, 0.0], len(mesh.points))
    final = list(problem.integrate(initial=initial, times=np.linspace(0, 1, 65), theta=0.5))[-1].values.reshape(2, -1)
    np.testing.assert_allclose(final.sum(0), 1, atol=1e-10)
    np.testing.assert_allclose(final[0] - final[1], np.exp(-1.0), atol=1e-5)
