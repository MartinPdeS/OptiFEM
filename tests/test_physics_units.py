"""Equivalent magnitudes and incompatible inputs across physics."""

import numpy as np
import pytest
import OptiFEM as fem

pint = pytest.importorskip("pint")
u = pint.UnitRegistry()


def test_thermal_and_static():
    mesh = fem.rectangle_mesh(size=[1, 1] * u.cm, shape=(4, 4))
    heat = fem.ThermalSolver(mesh=mesh, conductivity=2 * u.W / u.m / u.K)
    heat.set_temperature(boundary="x_min", temperature=u.Quantity(20, "degC"))
    heat.set_neumann(boundary="x_max", flux=1 * u.W / u.cm**2)
    temperature = heat.solve().temperature
    assert temperature.min() == pytest.approx(293.15)
    assert temperature.max() == pytest.approx(343.15)
    heat.set_robin(boundary="x_max", coefficient=200 * u.W / u.m**2 / u.K, ambient=303.15 * u.K)
    assert heat.solve().temperature.max() == pytest.approx(298.15)
    with pytest.raises(pint.DimensionalityError):
        heat.add_heat_source(power_density=1 * u.W / u.m**2)
    with pytest.raises(pint.DimensionalityError):
        fem.ElectrostaticSolver(mesh=mesh, permittivity=1 * u.F / u.m)
    field = fem.ElectrostaticSolver(mesh=mesh, permittivity=2 * u.dimensionless)
    field.set_voltage(boundary="x_min", voltage=0)
    field.set_voltage(boundary="x_max", voltage=100 * u.mV)
    np.testing.assert_allclose(field.solve().electric_field[:, 0], -10)


def test_solid_and_flow():
    mesh = fem.box_mesh(size=[2, 1, 1] * u.m, shape=(3, 2, 2))
    bar = fem.ElasticSolid(space=mesh, young=2 * u.GPa, poisson=0, clamp="x_min")
    result = bar.solve(tractions={"x_max": [1, 0, 0] * u.MPa})
    assert result.displacement[:, 0].max() == pytest.approx(0.001)
    with pytest.raises(pint.DimensionalityError):
        bar.solve(tractions={"x_max": [1, 0, 0] * u.N})
    with pytest.raises(ValueError):
        bar.solve(temperature_change=u.Quantity(20, "degC"))
    space = fem.rectangle_mesh(size=(1, 1), shape=(6, 6))
    _, flow = fem.duct_flow(space=space, viscosity=2 * u.cP, pressure_drop_per_length=1 * u.kPa / u.m)
    _, reference = fem.duct_flow(space=space, viscosity=0.002, pressure_drop_per_length=1000.0)
    assert flow == pytest.approx(reference)
    with pytest.raises(pint.DimensionalityError):
        fem.duct_flow(space=space, viscosity=1 * u.Pa, pressure_drop_per_length=1)


def test_thermal_evolution():
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(4, 4))
    heat = fem.EnthalpyHeat(mesh=mesh, capacity=2 * u.kJ / u.m**3 / u.K, conductivity=1 * u.W / u.m / u.K)
    state = heat.solve(initial=300 * u.K, source=1 * u.kW / u.m**3, step=500 * u.ms)
    np.testing.assert_allclose(state.values, 300.25)


def test_carriers_and_magnetostatics():
    space = fem.rectangle_mesh(size=(1, 1), shape=(12, 4))
    potential = 25 * space.points[:, 0] * u.mV
    density, flux = fem.carrier_transport(space=space, potential=potential, mobility=2000 * u.cm**2 / u.V / u.s, contacts={"x_min": 1 / u.cm**3, "x_max": 1 / u.cm**3}, thermal_voltage=25 * u.mV)
    np.testing.assert_allclose(density, 1e6, rtol=0.01)
    np.testing.assert_allclose(flux[:, 0], 5000, rtol=0.06)
    _, b = fem.magnetostatic_2d(space=space, permeability=2000 * u.mH / u.m, current_density=0.0003 * u.A / u.cm**2)
    _, b0 = fem.magnetostatic_2d(space=space, permeability=2, current_density=3)
    np.testing.assert_allclose(b, b0, atol=1e-12)


def test_acoustic_pressure_and_diffusion():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    p = fem.acoustic_pressure(space=mesh, speed=0.34 * u.km / u.s, frequency=0.05 * u.kHz, pressure=0.001 * u.kPa, drive="x_min")
    bare = fem.acoustic_pressure(space=mesh, speed=340, frequency=50, drive="x_min")
    np.testing.assert_allclose(p, bare)
    with pytest.raises(pint.DimensionalityError):
        fem.acoustic_pressure(space=mesh, speed=340, frequency=50, pressure=1 * u.W, drive="x_min")
    result = fem.solve_diffusion(space=mesh, diffusion=1 * u.cm, absorption=2 / u.m, leakage=0, volume_source=4 * u.kW / u.m**3)
    np.testing.assert_allclose(result, 2000)


def test_optical_envelope_and_particle():
    pulse = np.ones(16)
    field = fem.propagate_envelope(pulse=pulse * u.W**0.5, interval=1 * u.ps, length=100 * u.cm, steps=4, dispersion=0 * u.ps**2 / u.km, nonlinearity=1000 / u.W / u.km)
    np.testing.assert_allclose(field, fem.propagate_envelope(pulse=pulse, interval=1e-12, length=1, steps=4, dispersion=0, nonlinearity=1))
    with pytest.raises(pint.DimensionalityError):
        fem.particle_force(diameter=1 * u.s, positions=np.zeros((1, 3)) * u.m)


def test_waveguide_material_inputs():
    guide = fem.Waveguide(size=[3, 2] * u.um, background=1.44, resolution=8)
    guide.add_rectangle(name="core", width=500 * u.nm, height=0.3 * u.um, material=1.5)
    assert guide.size == pytest.approx((3e-6, 2e-6))
    with pytest.raises(pint.DimensionalityError):
        guide.add_circle(name="bad", radius=5 * u.W, material=2)
    thermal = fem.ThermalProperties(conductivity=2 * u.W / u.m / u.K, reference_temperature=u.Quantity(20, "degC"))
    assert thermal.reference_temperature == pytest.approx(293.15)
    assert fem.Microring(radius=4 * u.um).radius == pytest.approx(4e-6)


def test_mixed_waveguide_sensitivity():
    guide = fem.Waveguide(size=[2, 1] * u.um, background=1, resolution=8)
    result = guide.sensitivity(steps={"wavelength": 1 * u.nm}, wavelength=1550 * u.nm, target_index=0.92, order=2)
    exact = -1.55e-6 / (16e-12 * np.sqrt(1 - (1.55 / 4) ** 2))
    np.testing.assert_allclose(result["wavelength"].effective_indices, exact, rtol=5e-4)
    with pytest.raises(pint.DimensionalityError):
        fem.Material(index=lambda wave: 2 * u.V)(wavelength=1550 * u.nm)
