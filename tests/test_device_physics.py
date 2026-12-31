import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.device_physics import loaded_solid, flow_volume


def test_stop_balance():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 3, 3))
    options = dict(mesh=mesh, young=1e6, poisson=0.0, face="x_max", clamp="x_min", traction=1e5, steps=3)
    free, _, force, _, _ = loaded_solid(**options)
    np.testing.assert_allclose(free.displacement[:, 0], mesh.points[:, 0] * (0.1 + np.sqrt(1.01) - 1), atol=1e-9)
    assert force == 0
    for penalty in [1e7, 1e8]:
        _, pressure, force, penetration, reaction = loaded_solid(**options, stop=("x_max", 0.05, penalty))
        assert pressure.max() > 0 and 0 < penetration < 1e5 / penalty
        assert reaction[0] + 1e5 == pytest.approx(force, rel=1e-7)


def test_open_and_closed():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(5, 5, 5))
    opts = dict(mesh=mesh, speed=0.1, density=1, viscosity=1, inlet="y_max")
    sol, q, r = flow_volume(**opts, outlet="y_min")
    assert q > 0 and abs(q - r) < 0.05 * q
    assert sol.velocity[:, 1].min() < 0
    for model in ["wale", "smagorinsky", "mixing_length"]:
        sol, _, _ = flow_volume(**opts, outlet=None, model=model, scale=0.2, steps=2, duration=0.05)
        assert sol.effective_viscosity.max() > 1 and sol.history[-1] < 1e-8
        assert sol.velocity[:, 2].min() < 0


def test_cavity_heat_and_flow():
    from OptiFEM.device_physics import natural_convection

    mesh = fem.box_mesh(size=(0.003,) * 3, shape=(4, 4, 4))
    options = dict(mesh=mesh, density=1000, viscosity=0.001, conductivity=0.6, capacity=4.18e6, hot=301, cold=300)
    _, t, _ = natural_convection(**options, expansion=0)
    np.testing.assert_allclose(t, 301 - mesh.points[:, 0] / 0.003)
    flow, t, history = natural_convection(**options, expansion=2e-4)
    assert history[-1] < 1e-5 and len(history) > 1
    assert (flow.velocity[:, 2] @ (0.0015 - mesh.points[:, 0])) > 0
    assert t.max() <= 301 and t.min() >= 300
    with pytest.raises(ValueError):
        natural_convection(**options, expansion=0.11)


def test_prestress_stiffening():
    from OptiFEM.device_physics import prestressed_solid

    mesh = fem.box_mesh(size=(2, 1, 1), shape=(4, 2, 2))
    options = dict(mesh=mesh, young=1e6, poisson=0, clamp="x_min", face="x_max", density=1000)
    _, scale, low, shape = prestressed_solid(**options, traction=-1e4)
    _, twice, _, _ = prestressed_solid(**options, traction=-2e4)
    _, _, free, _ = prestressed_solid(**options, traction=0)
    _, _, high, _ = prestressed_solid(**options, traction=1e4)
    assert low < free < high and twice == pytest.approx(scale / 2)
    assert np.linalg.norm(shape, axis=1).max() == pytest.approx(1)
    with pytest.raises(ValueError, match="buckling"):
        prestressed_solid(**options, traction=-1.01e4 * scale)


def test_time_refinement():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    opts = dict(mesh=mesh, speed=0.1, density=1, viscosity=0.1, inlet="y_max", outlet=None, duration=0.5)
    reference = flow_volume(**opts, steps=48)[0]
    coarse = flow_volume(**opts)[0]
    history = []
    fine = flow_volume(**opts, time_tolerance=0.001, accepted=lambda t, e, f: history.append((t, e)))[0]
    assert len(history) > 1 and history[-1][0] == pytest.approx(0.5)
    assert np.max(np.array(history)[:, 1]) <= 0.001
    assert np.linalg.norm(fine.velocity - reference.velocity) < np.linalg.norm(coarse.velocity - reference.velocity)


@pytest.mark.parametrize("poisson", [None, 0.3])
def test_filtered_design(poisson):
    from OptiFEM.device_physics import compliance_design

    mesh = fem.box_mesh(size=(2, 1, 1), shape=(5, 3, 3))
    density, response, history, error = compliance_design(mesh=mesh, fixed="x_min", face="z_max", intensity=2, coefficient=100, fill=0.4, radius=0.5, iterations=4, poisson=poisson)
    assert np.average(density, weights=mesh.measures) == pytest.approx(0.4)
    assert error < 1e-6 and np.all(np.diff(history) <= 0) and history[-1] < 0.95
    assert np.isfinite(response.state).all()


def test_resolution_robust_adjoint():
    from OptiFEM.inverse_design import TwoMeshPortOptimizer

    mesh = fem.rectangle_mesh(size=(2, 1.2), shape=(10, 7))
    mask = abs(mesh.points[mesh.cells].mean(1)[:, 0] - 1) < 0.45
    model = TwoMeshPortOptimizer(mesh=mesh, design=mask, background=1, material=2, wavelengths=[1.0], targets={2: 0.5, 3: 0.5}, radius=0.25, variations=[0, -0.01, 0.01], aggregation="rms")
    x = np.full(mask.sum(), 0.4)
    d = np.random.default_rng(42).standard_normal(len(x))
    value, gradient, _ = model.evaluate(variables=x)
    fd = (model.evaluate(variables=x + 1e-5 * d)[0] - model.evaluate(variables=x - 1e-5 * d)[0]) / 2e-5
    assert gradient @ d == pytest.approx(fd, rel=1e-5)
    assert model.optimize(initial=x, iterations=2).history[-1] < value


@pytest.mark.parametrize("outlet", ["y_min", None])
def test_sst_box(outlet):
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(5, 5, 5))
    options = dict(mesh=mesh, speed=1, density=1, viscosity=0.001, inlet="y_max", outlet=outlet, model="sst", scale=0.05, steps=4, duration=0.001)
    solution, inlet, exit_rate = flow_volume(**options)
    assert solution.effective_viscosity.max() > 0.001
    assert solution.effective_viscosity.min() >= 0.001
    assert solution.history[-1] < 1e-8
    if outlet:
        assert inlet > 0 and abs(inlet - exit_rate) < 0.05 * inlet
    with pytest.raises(ValueError, match="fixed transient"):
        flow_volume(**options, time_tolerance=0.01)
