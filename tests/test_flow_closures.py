"""Manufactured shear, pair momentum exchange and moving-wall balance."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("model", ["carreau", "mixing_length", "smagorinsky", "wale"])
def test_shear_stress(model):
    for n in (2, 3, 4):
        mesh = fem.box_mesh(size=(1, 1, 1), shape=(n, n, n))
        velocity = np.zeros_like(mesh.points)
        velocity[:, 0] = 2 * mesh.points[:, 1]
        closure = fem.FlowClosure(model=model, scale=0.1, plateau=0.2)
        flow = fem.laminar_flow(mesh=mesh, previous=velocity, dt=0.01, density=1, viscosity=1, boundary_velocity=velocity[np.unique(mesh.boundary_facets)], closure=closure)
        expected = {"wale": 1.0, "carreau": 0.2 + 0.8 * 1.04 ** (-0.25), "mixing_length": 1.02, "smagorinsky": 1 + 0.02 * mesh.measures ** (2 / 3)}[model]
        np.testing.assert_allclose(flow.velocity, velocity, atol=1e-10)
        np.testing.assert_allclose(flow.effective_viscosity, expected, rtol=1e-10)
        np.testing.assert_allclose(flow.reactions[mesh.points[:, 1] == 1, 0].sum(), 2 * np.mean(expected), rtol=1e-8)


def test_particle_momentum():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    speed = np.array([[0.1, 0, 0], [0.1, 0, 0]])
    dt = 0.001
    out = fem.suspension_step(mesh=mesh, previous=np.zeros_like(mesh.points), dt=dt, positions=[[0.46, 0.5, 0.5], [0.54, 0.5, 0.5]], velocities=speed, diameter=0.1, particle_density=10, stiffness=1, density=1, viscosity=0.1, boundary_velocity=0)
    mass = 10 * np.pi * 0.1**3 / 6
    np.testing.assert_allclose(out["reaction"].sum(0) * dt + mass * (out["velocities"] - speed).sum(0), 0, atol=1e-18)
    assert out["velocities"][1, 0] > out["velocities"][0, 0]
    assert np.linalg.norm(out["flow"].velocity) > 0


def test_wall_balance():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    wall = fem.sliding_wall_step(mesh=mesh, previous=np.zeros_like(mesh.points), dt=0.05, viscosity=1, density=1, wall="z_max", direction=[1, 0, 0], mass=1, stiffness=2, damping=0.1, displacement=0, speed=0, drive=1)
    assert wall["force"] < 0 and 0 < wall["speed"] < 0.05
    assert 20.1 * wall["speed"] + 2 * wall["displacement"] == pytest.approx(1 + wall["force"], abs=1e-7)


def test_pair_search():
    """Compare contact forces across bin boundaries against all pairs."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    centers = np.random.default_rng(42).uniform(0.35, 0.65, (35, 3))
    dt = 0.0001
    out = fem.suspension_step(mesh=mesh, previous=np.zeros_like(mesh.points), dt=dt, positions=centers, velocities=np.zeros_like(centers), diameter=0.1, particle_density=10, stiffness=1, density=1, viscosity=0.1, boundary_velocity=0)
    delta = centers[:, None] - centers[None, :]
    distance = np.linalg.norm(delta, axis=2) + np.eye(len(centers))
    expected = (delta * np.maximum(0, 0.1 / distance - 1)[:, :, None]).sum(1)
    np.testing.assert_allclose(out["velocities"] * (10 * np.pi * 0.1**3 / (6 * dt) + 3 * np.pi * 0.1**2), expected, atol=1e-14)


def test_moving_mesh_shear():
    """An affine travelling shear is exact on a shearing ALE grid."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    old = mesh.points.copy()
    old[:, 1] -= 0.02 * old[:, 2]
    previous = np.zeros_like(old)
    previous[:, 0] = old[:, 1]
    previous[:, 1] = 0.2
    exact = previous.copy()
    exact[:, 0] = mesh.points[:, 1] - 0.02
    options = dict(mesh=mesh, previous=previous, dt=0.1, viscosity=1, density=1, boundary_velocity=exact[np.unique(mesh.boundary_facets)])
    flow = fem.laminar_flow(previous_points=old, **options)
    np.testing.assert_allclose(flow.velocity, exact, atol=1e-8)
    with pytest.raises(ValueError, match="folds"):
        fem.laminar_flow(previous_points=old * [-1, 1, 1], **options)


def test_compliant_roof():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    x, y, z = mesh.points.T
    mode = np.zeros_like(mesh.points)
    mode[:, 2] = 16 * x * (1 - x) * y * (1 - y) * z
    previous = np.zeros_like(mode)
    position = speed = 0.0
    for _ in range(3):
        state = fem.compliant_channel_step(mesh=mesh, previous=previous, dt=0.01, viscosity=1, density=1, mode=mode, mass=1, stiffness=10, damping=1, displacement=position, speed=speed, drive=-1)
        assert state["displacement"] < position
        assert (state["speed"] - speed) / 0.01 + state["speed"] + 10 * state["displacement"] == pytest.approx(state["force"] - 1, abs=1e-6)
        np.testing.assert_allclose(state["mesh"].points, mesh.points + state["displacement"] * mode)
        position, speed, previous = state["displacement"], state["speed"], state["flow"].velocity


@pytest.mark.parametrize("reynolds,friction", [(543.496, 0.0543496), (1000.512, 0.0500256)])
def test_sst_bulk(reynolds, friction):
    """Match Lee and Moser (2015) DNS bulk speed and refine the wall grid independently."""
    mesh = fem.rectangle_mesh(size=(4, 2), shape=(5, 33))
    estimates = []
    for intervals in (80, 160, 320):
        solution = fem.turbulent_channel(mesh=mesh, friction_reynolds=reynolds, viscosity=friction / reynolds, density=1, model="sst", intervals=intervals)
        assert np.min(solution["specific_dissipation"]) > 0
        assert np.min(solution["turbulent_energy"]) >= 0
        estimates.append(solution["bulk"])
    assert estimates[-1] == pytest.approx(1, rel=0.025)
    assert abs(estimates[-1] - estimates[-2]) < 0.5 * abs(estimates[-2] - estimates[-3])


def test_brownian_recoil():
    mesh = fem.box_mesh(size=(1e-4,) * 3, shape=(3, 3, 3))
    diameters = np.array([1e-6, 2e-6])
    dt = 1e-9
    state = fem.suspension_step(
        mesh=mesh, previous=np.zeros_like(mesh.points), dt=dt, positions=np.array([[4, 5, 5], [6, 5, 5]]) * 1e-5, velocities=np.zeros((2, 3)), diameter=diameters, particle_density=1000, stiffness=0.01, density=1000, viscosity=0.001, boundary_velocity=0, temperature=300, rng=np.random.default_rng(42)
    )
    masses = 1000 * np.pi * diameters**3 / 6
    assert np.linalg.norm(state["velocities"]) > 0
    np.testing.assert_allclose(masses @ state["velocities"] + dt * state["reaction"].sum(0), 0, atol=1e-31)


def test_manipulation():
    centers = [[0, 0.125], [0, -0.125]]
    force = fem.particle_force(positions=centers, diameter=0.01, contrast=0.5, wavelength=1, acoustic_energy=1)
    np.testing.assert_allclose(force[:, 1], np.array([1, -1]) * 4 * np.pi**2 * 0.005**3)
    force = fem.particle_force(positions=centers, diameter=[0.01, 0.02], factor=-0.2, permittivity=1, field_gradient=[0, 1])
    assert force[0, 1] < 0 and force[1, 1] == pytest.approx(8 * force[0, 1])


def test_solved_particle_field():
    """Recover a quadratic potential away from the boundary and a standing pressure wave."""
    errors = []
    for n in (12, 24, 48):
        mesh = fem.rectangle_mesh(size=(1, 1), shape=(n, n))
        x, y = mesh.points.T
        centers = x[mesh.cells].mean(axis=1)
        interior = np.all((mesh.points[mesh.cells] > 0.1) & (mesh.points[mesh.cells] < 0.9), axis=(1, 2))
        force = fem.particle_force_density(
            mesh=mesh,
            pressure=np.cos(np.pi * x),
            density=1,
            sound_speed=1,
            compressibility_contrast=1,
        )
        electric = fem.particle_force_density(mesh=mesh, voltage=y**2, permittivity=1, factor=0.5)
        errors.append(np.max(abs(force[:, 0] - np.pi / 4 * np.sin(2 * np.pi * centers))))
        np.testing.assert_allclose(electric[interior, 1], (6 * y[mesh.cells].mean(axis=1))[interior], atol=2 / n)
    assert errors[-1] < 0.55 * errors[1] < 0.55**2 * errors[0]


def test_sst_decay():
    """Uniform free stream has exact omega and k decay far from walls."""
    mesh = fem.box_mesh(size=(1, 0.8, 0.6), shape=(4, 4, 4))
    errors = []
    for n in (4, 8, 16):
        k = np.ones(len(mesh.points))
        w = 2 * k
        for _ in range(n):
            state = fem.sst_step(mesh=mesh, velocity=np.zeros_like(mesh.points), kinetic=k, omega=w, distance=np.full_like(k, 1e8), density=1, viscosity=0.001, dt=1 / n)
            k, w = state["kinetic"], state["omega"]
        np.testing.assert_allclose(w, 2 / (1 + 0.0828 * 2), rtol=1e-10)
        errors.append(np.max(abs(k - (1 + 0.0828 * 2) ** (-0.09 / 0.0828))))
    assert errors[2] < 0.55 * errors[1] < 0.55**2 * errors[0]


def test_two_modes():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    x, y, z = mesh.points.T
    modes = np.zeros((2, len(x), 3))
    modes[0, :, 2] = x * (1 - x) * y * (1 - y) * z
    modes[1, :, 2] = modes[0, :, 2] * (2 * x - 1)
    response = fem.modal_wall_step(mesh=mesh, modes=modes, previous=np.zeros_like(mesh.points), mass=np.eye(2), stiffness=np.eye(2) * 10, damping=np.eye(2), displacement=[0, 0], speed=[0, 0], drive=[1, 0.5], dt=0.01, density=1, viscosity=0.1)
    np.testing.assert_allclose(101.1 * response["speed"], np.array([1, 0.5]) + response["force"], atol=2e-6)
    assert response["residual"] < 1e-6


def test_wale_rotation():
    """Solid rotation has zero symmetric strain and a nonzero squared-gradient deviator."""
    law = fem.FlowClosure(model="wale", scale=0.5)
    gradient = np.array([np.zeros((3, 3)), [[0, -2, 0], [2, 0, 0], [0, 0, 0]]])
    result = law.viscosity(gradient=gradient, strain=np.zeros(2), molecular=0.01, density=2, width=0.1)
    np.testing.assert_allclose(result, [0.01, 0.01 + 2 * (0.5 * 0.1) ** 2 * (32 / 3) ** 0.25])
