"""Two-level linear solves, cross-mesh duality and projected volume derivatives."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.mixed import ConstrainedSystem
from OptiFEM.topology import DensityFilter
from OptiFEM.workflows import PhysicsBlock, connect_physics, coupled_adjoint


@pytest.mark.parametrize("n", [12, 24, 48])
def test_two_level(n):
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(n, n))
    x, y = mesh.points.T
    labels = (x * 5).astype(int).clip(max=4)
    a = mesh.stiffness() + mesh.mass()
    exact = np.column_stack([np.sin(5 * x) + y, x * y])
    rhs = a @ exact
    counts = []
    for coarse in (False, True):
        cg = ConstrainedSystem(matrix=a, method="schwarz", partitions=labels, coarse=coarse, rtol=1e-10)
        result = cg.solve(rhs=rhs)
        assert max(result.relative_residual) < 1e-10
        np.testing.assert_allclose(result.values, exact, atol=2e-8, rtol=0)
        counts.append(len(cg.histories[0]) - 1)
    print(n, counts, max(result.relative_residual), np.max(abs(result.values - exact)))
    assert counts[1] < counts[0]
    options = dict(space=mesh, load=mesh.integral_weights(), coefficient=2, observation=x + y)
    direct = fem.material_response(**options)
    iterative = fem.material_response(**options, partitions=labels, rtol=1e-11)
    np.testing.assert_allclose(iterative.gradient, direct.gradient, rtol=1e-7, atol=1e-9)
    with pytest.raises(RuntimeError, match="reached"):
        ConstrainedSystem(matrix=a, method="schwarz", partitions=labels, limit=1).solve(rhs=rhs)


def test_weighted_projection():
    sites = np.array([[0, 0], [1, 0], [0, 2], [1, 1]], float)
    volumes = np.array([1, 2, 4, 3])
    kernel = DensityFilter(points=sites, radius=1.6, volumes=volumes)
    x = np.array([0.3, -0.4, 1.3, 0.1])
    direction = np.array([-2, 3, 1, 1.2])
    for sharpness in (1, 4):
        options = dict(sharpness=sharpness, fill=0.37)
        rho, back = kernel.project(parameters=x, **options)
        assert volumes @ rho == pytest.approx(3.7)
        np.testing.assert_allclose(back(volumes), 0, atol=1e-13)
        for h in (1e-4, 1e-5, 1e-6):
            a, b = (kernel.project(parameters=x + sign * h * direction, **options)[0] for sign in [1, -1])
            assert back(2 * rho) @ direction == pytest.approx((a @ a - b @ b) / (2 * h), rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("method", ["anderson", "segregated", "newton_krylov"])
def test_feedback(method):
    meshes = {"source": fem.rectangle_mesh(size=(1, 1), shape=(5, 4)), "heat": fem.rectangle_mesh(size=(1, 1), shape=(3, 3))}
    seed = 1 + meshes["source"].points[:, 0]
    weight = meshes["heat"].points[:, 1]
    initial = {k: np.zeros(len(v.points)) for k, v in meshes.items()}

    def forward(p):
        blocks = {"source": PhysicsBlock(lambda f, *_: p * seed - 0.1 * f["T"], "W", {"T": "K"}), "heat": PhysicsBlock(lambda f, *_: 0.3 * f["P"], "K", {"P": "W"}, ("P",))}
        system = connect_physics(blocks=blocks, links={"source": {"T": "heat"}, "heat": {"P": "source"}}, meshes=meshes)
        state = system.solve(initial=initial, rtol=1e-12, atol=1e-14)
        return system, state, weight @ state.fields["heat"] + p * p

    system, state, _ = forward(1.2)
    pullbacks = {"source": lambda f, d: ({"T": -0.1 * d}, [seed @ d]), "heat": lambda f, d: ({"P": 0.3 * d}, [0.0])}
    options = dict(system=system, state=state, objectives={"heat": weight}, direct=[2.4], method=method, pullbacks=pullbacks)
    result = coupled_adjoint(**options)
    for h in (1e-3, 1e-4, 1e-5):
        assert result.gradient[0] == pytest.approx((forward(1.2 + h)[2] - forward(1.2 - h)[2]) / (2 * h), rel=1e-8)
    with pytest.raises(ValueError, match="shape"):
        coupled_adjoint(**(options | dict(objectives={"heat": 1})))


def test_regulated_heater():
    from OptiFEM.material_design import regulated_heater

    mesh = fem.rectangle_mesh(size=(1, 1), shape=(12, 8))
    load = mesh.integral_weights()
    x = mesh.points[:, 0]

    def solve(k):
        return fem.material_response(space=mesh, load=load, coefficient=k, partitions=(x * 3).astype(int))

    base = solve(2)
    assert regulated_heater(response=base, feedback=0).value == pytest.approx(base.value)
    result = regulated_heater(response=base, feedback=2)
    assert result.value == pytest.approx((np.sqrt(1 + 8 * base.value) - 1) / 4)
    for h in (1e-3, 1e-4, 1e-5):
        a, b = (regulated_heater(response=solve(2 + sign * h), feedback=2).value for sign in [1, -1])
        assert result.gradient.sum() == pytest.approx((a - b) / (2 * h), rel=1e-6)


def test_steady_schwarz():
    mesh = fem.rectangle_mesh(size=(2, 1), shape=(48, 24))
    heat = fem.ThermalSolver(mesh=mesh, conductivity=2)
    heat.set_temperature(boundary="x_min", temperature=300)
    for flux in (2, 3):
        heat.set_neumann(boundary="x_max", flux=flux)
        field = heat.solve(backend="cpu", preconditioner="schwarz", reuse=True)
        np.testing.assert_allclose(field.values, 300 + flux * mesh.points[:, 0] / 2, atol=2e-8, rtol=0)
    with pytest.raises(ValueError, match="assembled"):
        heat.solve(backend="cpu", preconditioner="schwarz", matrix_free=True)


def test_continuation():
    mesh = fem.rectangle_mesh(size=(2, 1), shape=(12, 6))
    centers = mesh.points[mesh.cells].mean(axis=1)
    kernel = DensityFilter(points=centers, volumes=mesh.measures, radius=0.25)
    load = mesh.integral_weights()

    def objective(rho):
        result = fem.material_response(space=mesh, load=load, coefficient=1 + 9 * rho**3)
        return result.value, result.gradient * 27 * rho**2

    stages = kernel.minimize(evaluate=objective, fill=0.4, iterations=3)
    assert len(stages) == 3
    for i, (density, result) in enumerate(stages):
        assert mesh.measures @ density == pytest.approx(0.4 * mesh.measures.sum())
        assert np.all(np.diff(result.objectives) <= 0)
        if i:
            assert result.objectives[0] == pytest.approx(stages[i - 1][1].objectives[-1])
    assert stages[-1][1].objectives[-1] < 0.9 * stages[0][1].objectives[0]
    with pytest.raises(ValueError):
        kernel.minimize(evaluate=objective, fill=0.4, stages=(2, 1))


def test_recycled_columns():
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(36, 31))
    x, y = mesh.points.T
    a = mesh.stiffness() + mesh.mass()
    solver = fem.SchwarzSolver(matrix=a, partitions=np.minimum((x * 6).astype(int), 5), coarse=True)
    first, second = np.sin(7 * x) + y, x * y
    exact = np.column_stack([first, second, first, 3 * first - second, x * 0])
    rhs = a @ exact
    progress = []
    solution, history = solver.solve(rhs=rhs, rtol=1e-9, callback=progress.append)
    assert progress == [value for trace in history for value in trace]
    np.testing.assert_allclose(solution, exact, atol=1e-7, rtol=0)
    assert len(history[2]) <= 2 and len(history[3]) < len(history[0])
    assert history[4] == (0.0,)
    for j in range(4):
        assert np.linalg.norm((a @ solution[:, j]) - rhs[:, j]) <= 1e-9 * np.linalg.norm(rhs[:, j])
    assert all(len(h) == 1 for h in solver.solve(rhs=rhs, initial=exact)[1])
    with pytest.raises(ValueError):
        solver.solve(rhs=rhs, initial=x)


def test_large_coupled_feedback():
    # Fixed-point iteration diverges. Power (W) and temperature rise (K)
    # differ by six orders of magnitude. The linear solution is exact.
    x = np.linspace(0.1, 1, 4096)
    system = fem.CoupledSystem(responses={"power": lambda f, *_: 1e-6 * (x - 2 * f["heat"]), "heat": lambda f, *_: 1e6 * f["power"]})
    initial = {"power": x * 1e-7, "heat": np.zeros_like(x)}
    with pytest.raises(ValueError, match="256"):
        system.solve(initial=initial, method="newton")
    state = system.solve(initial=initial, method="newton_krylov", rtol=1e-9, atol=1e-15, iterations=6)
    np.testing.assert_allclose(state.fields["heat"], x / 3, rtol=1e-8)
    np.testing.assert_allclose(state.fields["power"], x / 3e6, rtol=1e-8)
    assert max(state.history[-1].values()) <= 1
    assert np.all(initial["heat"] == 0)


def test_krylov_time_and_breakdown():
    system = fem.CoupledSystem(responses={"u": lambda f, old, time, dt: old["u"] - dt * f["u"]})
    initial = np.linspace(1, 2, 300)
    result = system.solve(initial={"u": initial}, method="newton_krylov", dt=0.25, time=0.25)
    np.testing.assert_allclose(result.fields["u"], initial / 1.25, atol=1e-9)
    singular = fem.CoupledSystem(responses={"x": lambda f, *_: f["x"] + 1})
    with pytest.raises(RuntimeError, match="stalled"):
        singular.solve(initial={"x": 0.0}, method="newton_krylov")


def test_complex_nonlinear_feedback():
    """Conjugation requires a real-linear derivative of the complex field."""
    exact = np.linspace(0.1, 0.9, 300) + 0.4j
    drive = exact + 0.2 * exact.conj() ** 2
    probes = []

    def response(fields, *_):
        probes.append(fields["wave"].copy())
        return drive - 0.2 * fields["wave"].conj() ** 2

    system = fem.CoupledSystem(responses={"wave": response})
    state = system.solve(initial={"wave": np.zeros_like(exact)}, method="newton_krylov", atol={"wave": 1e-11}, rtol=1e-10)
    np.testing.assert_allclose(state.fields["wave"], exact, atol=2e-10, rtol=0)
    assert all(not np.array_equal(a, b) for a, b in zip(probes, probes[1:]))
