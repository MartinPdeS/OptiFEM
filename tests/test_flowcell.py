"""Flow-cell checks in SI units."""

import numpy as np
import pytest
import OptiFEM as fem


def test_poiseuille_transit():
    """Recover pressure loss and both axial and off-axis transit times."""
    errors = []
    for n in (6, 12, 24):
        mesh = fem.rectangle_mesh(size=(400e-6, 100e-6), shape=(2 * n, n))
        result = fem.flow_cell(mesh=mesh, speed=0.002, viscosity=0.001, density=1000)
        paths = fem.trace_particles(mesh=mesh, velocity=result["velocity"], seeds=[[0, 50e-6], [0, 30e-6]], duration=0.3, steps=128)
        exact = np.array([0.64, 0.2, 0.2 / (4 * 0.3 * 0.7)])
        errors.append(abs(np.r_[result["drop"], paths["stop"]] / exact - 1))
        assert result["imbalance"] < 1e-8
    assert np.all(errors[2] < 0.015)
    assert np.all(errors[0] > 5 * errors[2])


def test_transient_velocity():
    """A uniform acceleration exactly balances the discrete inertial load."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(10, 8))
    previous = np.broadcast_to([0.23, -0.1], mesh.points.shape)
    target = previous + [0.05, 0.03]
    flow = fem.laminar_flow(mesh=mesh, density=2, viscosity=0.1, previous=previous, dt=0.1, force=[1, 0.6], boundary_velocity=target[0])
    np.testing.assert_allclose(flow.velocity, target, atol=1e-8)
    np.testing.assert_allclose(flow.pressure, 0, atol=1e-7)
    frames = np.array([previous, target])
    start = np.array([[0.2, 0.7]])
    path = fem.trace_particles(mesh=mesh, velocity=frames, seeds=start, duration=0.1, steps=10)
    np.testing.assert_allclose(path["positions"][-1], start + 0.1 * (target[0] + previous[0]) / 2, atol=1e-12)


def test_rotating_tracers():
    """Resolve curved paths at second order in a linear rotation field."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(12, 13))
    x, y = mesh.points.T - 0.5
    velocity = np.column_stack((-y, x))
    errors = []
    for n in (8, 16, 32):
        path = fem.trace_particles(mesh=mesh, velocity=velocity, seeds=[[0.75, 0.5]], duration=np.pi / 2, steps=n)
        errors.append(np.linalg.norm(path["positions"][-1, 0] - [0.5, 0.75]))
    assert errors[0] > 3.8 * errors[1] > 3.8**2 * errors[2]
    assert errors[-1] < 0.0002


def test_first_boundary():
    """A long step cannot jump through a gap into another fluid region."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(10, 10))
    x, y = mesh.points[mesh.cells].mean(1).T
    cells = mesh.cells[~((x > 0.4) & (x < 0.6) & (y > 0.2))]
    nodes, ids = np.unique(cells.ravel(), return_inverse=True)
    mesh = fem.FunctionSpace(points=mesh.points[nodes], cells=ids.reshape(-1, 3))
    velocity = np.broadcast_to([1.0, 0.0], mesh.points.shape)
    result = fem.trace_particles(mesh=mesh, velocity=velocity, seeds=[[0.1, 0.53], [0.1, 0.13]], duration=1.0, steps=1)
    np.testing.assert_allclose(result["stop"], [0.3, 0.9], atol=1e-12)
    with pytest.raises(ValueError):
        fem.trace_particles(mesh=mesh, velocity=velocity, seeds=[[0.5, 0.5]], duration=1, steps=1)


def test_transport():
    """An isothermal channel stays uniform throughout startup."""
    mesh = fem.rectangle_mesh(size=(400e-6, 100e-6), shape=(24, 8))
    options = dict(mesh=mesh, speed=0.002, viscosity=0.001, density=1000)
    result = fem.flow_cell(**options, duration=0.001, steps=6, wall_temperature=299, inlet_temperature=299)
    np.testing.assert_allclose(result["scalar"], 299, atol=1e-7, rtol=0)
    assert result["velocity"].shape == (7, len(mesh.points), 2)
    assert np.linalg.norm(result["velocity"][0]) == 0
    dye = fem.flow_cell(**options, mixing=True, diffusivity=1.0e-8)["scalar"][-1]
    x, y = mesh.points.T
    assert np.ptp(dye[x == x.max()]) < 0.9
    assert dye[y == y.max()].mean() > dye[y == y.min()].mean()


@pytest.mark.parametrize("re_tau, friction_speed", [(543.496, 0.0543496), (1000.512, 0.0500256)])
def test_turbulent_channel(re_tau, friction_speed):
    """Compare bulk U+ within 2% of Lee and Moser (2015) DNS at two Reynolds numbers."""
    errors = []
    for count in (17, 33, 65):
        mesh = fem.rectangle_mesh(size=(4, 2), shape=(5, count))
        run = fem.turbulent_channel(mesh=mesh, friction_reynolds=re_tau, viscosity=friction_speed / re_tau, density=1)
        assert run["bulk"] == pytest.approx(1, rel=0.02)
        assert run["drop"] == pytest.approx(4 * friction_speed**2)
        assert run["imbalance"] < 1e-12
        walls = np.isin(mesh.points[:, 1], [mesh.points[:, 1].min(), mesh.points[:, 1].max()])
        assert not run["velocity"][0, walls].any() and not run["eddy_ratio"][walls].any()
        assert np.all(run["eddy_ratio"] >= 0)
        mean = mesh.measures @ run["velocity"][0, mesh.cells, 0].mean(1) / mesh.measures.sum()
        errors.append(abs(mean - run["bulk"]))
    assert errors[2] < errors[1] < errors[0]


def test_turbulence_scope():
    """Reject inappropriate geometry and out-of-range friction Reynolds numbers."""
    mesh = fem.rectangle_mesh(size=(4, 2), shape=(5, 5))
    with pytest.raises(ValueError, match="Reynolds"):
        fem.turbulent_channel(mesh=mesh, friction_reynolds=20, viscosity=0.001, density=1000)
    cut = fem.FunctionSpace(points=mesh.points, cells=mesh.cells[1:])
    with pytest.raises(ValueError, match="straight"):
        fem.turbulent_channel(mesh=cut, friction_reynolds=550, viscosity=0.001, density=1000)


@pytest.mark.parametrize("dimension", [2, 3])
def test_streamline_shear(dimension):
    """Through-flow across affine shear balances pressure gradient and body force."""
    factory = fem.rectangle_mesh if dimension == 2 else fem.box_mesh
    mesh = factory(size=(1, 0.8, 0.6)[:dimension], shape=(6, 5, 4)[:dimension])
    target = np.zeros_like(mesh.points)
    target[:, 0] = 0.3 + mesh.points[:, 1]
    target[:, 1] = 0.2
    nodes = np.unique(mesh.boundary_facets)
    flow = fem.laminar_flow(mesh=mesh, density=2, viscosity=0.1, boundary_velocity=target[nodes], force=[0.7, 0, 0][:dimension], streamline=True, tolerance=1e-11)
    np.testing.assert_allclose(flow.velocity, target, atol=1e-9)
    np.testing.assert_allclose(flow.pressure, 0.3 * (mesh.points[:, 0] - mesh.points[0, 0]), atol=1e-9)


@pytest.mark.parametrize("model", ["cess", "sst"])
def test_wall_heating(model):
    mesh = fem.rectangle_mesh(size=(0.2, 0.02), shape=(5, 80))
    args = dict(mesh=mesh, model=model, friction_reynolds=550, viscosity=0.001, density=1000, heat_capacity=4180, inlet_bulk=300)
    hot = fem.turbulent_channel(**args, wall_flux=10000)
    cold = fem.turbulent_channel(**args, wall_flux=-10000)
    assert (hot["outlet_bulk"] - 300) * 4180 * 1000 * hot["bulk"] * 0.02 == pytest.approx(4000)
    np.testing.assert_allclose(hot["temperature"] + cold["temperature"], 600)
    assert hot["outlet_wall"] > hot["outlet_bulk"] > 300
    assert hot["nusselt"] == pytest.approx(10000 * 0.04 / (0.6 * (hot["outlet_wall"] - hot["outlet_bulk"])))
    assert hot["heat_flux"].min() == pytest.approx(0, abs=1e-8)
    assert hot["heat_flux"].max() == pytest.approx(10000)
    with pytest.raises(ValueError):
        fem.turbulent_channel(**args, wall_flux=1, turbulent_prandtl=0)


def test_transition_enthalpy():
    from OptiFEM.materials import thermal_transition

    args = dict(midpoint=300, width=10, latent_heat=2e8, hot_ratio=2, relaxation_time=3, relaxed_ratio=0.5, time=3)
    for t in (np.linspace(290, 310, 4), np.linspace(310, 290, 13), np.linspace(290, 310, 80)):
        phase, factor, extra = thermal_transition(temperature=t[1:], previous=t[:-1], **args)
        assert np.dot(extra, np.diff(t)) == pytest.approx(np.sign(t[-1] - t[0]) * 2e8)
        np.testing.assert_allclose(factor, (1 + phase) * (0.5 + 0.5 / np.e))
    assert thermal_transition(temperature=300, previous=300, **args)[2] == pytest.approx(3e7)
