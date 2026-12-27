"""Phase-field conservation, manufactured waves and membrane force checks."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("dimension", [2, 3])
def test_periodic_shear(dimension):
    """Single sinusoidal shearing mode has a known exponential decay."""
    shape = (16,) * dimension
    velocity = np.zeros((*shape, dimension))
    velocity[..., 0] = np.sin(np.indices(shape)[1] * 2 * np.pi / 16)
    errors = []
    for steps in (4, 8, 16):
        state = velocity
        for _ in range(steps):
            result = fem.droplet_step(phase=np.ones(shape), velocity=state, size=np.ones(dimension), dt=0.02 / steps, density=1, viscosity=0.1, tension=1, thickness=0.1, mobility=0.001)
            state = result["velocity"]
        errors.append(np.max(abs(state - velocity * np.exp(-0.002 * (2 * np.pi) ** 2))))
        np.testing.assert_allclose(result["phase"], 1)
    assert errors[2] < 0.55 * errors[1] < 0.55**2 * errors[0]


def test_droplet():
    x, y = np.indices((64, 64)) / 64 - 0.5
    phase = np.tanh((0.2 - np.hypot(x, 1.3 * y)) / 0.04)
    velocity = np.zeros((*phase.shape, 2))
    conserved = phase.mean()
    history = []
    for _ in range(20):
        result = fem.droplet_step(phase=phase, velocity=velocity, size=[1, 1], dt=1e-4, density=1, viscosity=0.05, tension=0.1, thickness=0.03, mobility=0.01)
        phase, velocity = result["phase"], result["velocity"]
        history.append(result["energy"])
    assert phase.mean() == pytest.approx(conserved, abs=1e-12)
    assert np.max(abs(velocity)) > 1e-5
    assert history[-1] < history[0]
    np.testing.assert_allclose(velocity.mean((0, 1)), 0, atol=1e-12)


def test_distributed_roof():
    reference = fem.box_mesh(size=(1, 1, 1), shape=(5, 5, 4))
    options = dict(mesh=reference, previous=np.zeros_like(reference.points), speed=0, displacement=0, dt=0.01, density=1, viscosity=0.1, areal_mass=2, tension=20)
    idle = fem.membrane_step(pressure=0, **options)
    assert idle["residual"] == 0 and len(idle["nodes"]) == 9
    pressure = np.zeros(9)
    pressure[4] = 1
    state = fem.membrane_step(pressure=pressure, **options)
    assert state["residual"] < 1e-6
    assert np.argmax(state["displacement"]) == 4
    np.testing.assert_allclose(state["speed"] * 0.01, state["displacement"])
    np.testing.assert_allclose(state["flow"].velocity[state["nodes"], 2], state["speed"])
    # Unit square, uniform P1 triangular grid, five-point membrane stencil.
    xy = reference.points[state["nodes"], :2]
    near = np.isclose(np.linalg.norm(xy - xy[4], axis=1), 0.25)
    spring = 20 * (4 * state["displacement"][4] - state["displacement"][near].sum())
    assert spring + 2 / 16 * state["speed"][4] / 0.01 == pytest.approx(1 / 16 + state["force"][4], abs=1e-7)


@pytest.mark.parametrize("dim", [2, 3])
def test_variable_density(dim):
    """Check mass, momentum and projected divergence for two unequal phases."""
    shape = (16,) * dim
    x, y = np.indices(shape)[:2] * 2 * np.pi / 16
    phase = 0.5 * np.cos(x) + 0.3 * np.sin(y)
    velocity = np.zeros((*shape, dim))
    velocity[..., 0] = 0.2 + np.cos(y)
    velocity[..., 1] = np.sin(x)
    result = fem.droplet_step(phase=phase, velocity=velocity, size=np.ones(dim), dt=1e-4, density=[1.0, 2.0], viscosity=[0.05, 0.1], tension=0.1, thickness=0.1, mobility=0.002)
    axes = tuple(range(dim))
    assert abs(result["phase"].mean() - phase.mean()) < 1e-12
    before = np.mean((1.5 + 0.5 * phase[..., None]) * velocity, axis=axes)
    after = np.mean((1.5 + 0.5 * result["phase"][..., None]) * result["velocity"], axis=axes)
    np.testing.assert_allclose(before, after, atol=1e-12)
    wave = np.fft.fftfreq(16) * 16
    wave[8] = 0
    gradient = np.stack(np.meshgrid(*([wave] * dim), indexing="ij"), axis=-1)
    assert np.max(abs(np.sum(gradient * np.fft.fftn(result["velocity"], axes=axes), axis=-1))) / phase.size < 1e-10
