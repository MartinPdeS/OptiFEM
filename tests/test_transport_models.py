"""Reduced transport, actuation and nonlinear mode references."""

import numpy as np
import pytest
import OptiFEM as fem


def test_square_duct():
    """Compare with the separated odd Fourier series for square duct flow."""
    odd = np.arange(1, 100, 2)
    reference = (1 - 192 / np.pi**5 * np.sum(np.tanh(odd * np.pi / 2) / odd**5)) / 12
    errors = []
    for n in (8, 16, 32):
        mesh = fem.rectangle_mesh(size=(1, 1), shape=(n, n))
        velocity, flow = fem.duct_flow(space=mesh, viscosity=2, pressure_drop_per_length=2)
        assert np.min(velocity) >= 0
        errors.append(abs(flow - reference))
    assert errors[-1] < errors[0] / 10 and errors[-1] < reference * 0.005


@pytest.mark.parametrize("species", ["electron", "hole"])
def test_drift(species):
    """Uniform density has pure drift, Boltzmann equilibrium has zero current."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(24, 4))
    x = mesh.points[:, 0]
    sign = 1 if species == "electron" else -1
    inputs = dict(space=mesh, potential=0.025 * x, thermal_voltage=0.025, mobility=0.2, species=species)
    density, flux = fem.carrier_transport(**inputs, contacts={"x_min": 1, "x_max": 1})
    np.testing.assert_allclose(density, 1, atol=0.002)
    np.testing.assert_allclose(flux[:, 0], sign * 0.005, atol=0.00012)
    density, flux = fem.carrier_transport(**inputs, contacts={"x_min": 1, "x_max": np.exp(sign)})
    np.testing.assert_allclose(density, np.exp(sign * x))
    np.testing.assert_allclose(flux, 0, atol=1e-12)


def test_kerr():
    """Check zero-power limit and integrated self-focusing index change."""
    mesh = fem.rectangle_mesh(size=(4e-6, 4e-6), shape=(12, 12))
    args = dict(space=mesh, wavelength=1e-6, refractive_index=1.5, nonlinear_index=1e-15)
    zero = fem.solve_kerr_mode(**args, power=0)
    effective, field, index, history = fem.solve_kerr_mode(**args, power=1, tolerance=1e-11)
    assert effective > zero[0] and history[-1] < 1e-11
    assert (index - 1.5) @ mesh.measures == pytest.approx(1e-15, rel=1e-6, abs=0)
    assert field @ (mesh.mass() @ field) == pytest.approx(1)


def test_actuator():
    """A longitudinal actuator expands by d times the applied voltage."""
    mesh = fem.box_mesh(size=(0.01, 0.001, 0.001), shape=(6, 3, 3))
    solid = fem.ElasticSolid(space=mesh, young=70e9, poisson=0.3, clamp="x_min")
    tensor = np.zeros((3, 3, 3))
    tensor[0, 0, 0] = 2e-10
    result = solid.actuator(electric_field=[1e4, 0, 0], piezoelectric=tensor)
    np.testing.assert_allclose(result.displacement[:, 0], mesh.points[:, 0] * 2e-6, atol=1e-17)
