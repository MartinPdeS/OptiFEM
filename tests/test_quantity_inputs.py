"""Dimensional checks at solver, transfer and integration boundaries."""

import numpy as np
import pytest
import OptiFEM as fem

pint = pytest.importorskip("pint")
units = pint.UnitRegistry()


def test_quantity_guide():
    """Changing input units must preserve the propagation constant."""
    space = fem.rectangle_mesh(size=(2 * units.um, 1000 * units.nm), shape=(8, 4))
    np.testing.assert_allclose(space.points.max(axis=0), [2e-6, 1e-6], atol=0)
    modes = fem.solve_vector_modes(
        space=space,
        wavelength=1550 * units.nm,
        target_index=0.92,
        refractive_index=1,
        order=2,
    )
    reference = fem.solve_vector_modes(space=space, wavelength=1.55e-6, target_index=0.92, refractive_index=1, order=2)
    np.testing.assert_allclose(modes.effective_indices, reference.effective_indices, rtol=1e-9)
    np.testing.assert_allclose(modes.normalized(power=3 * units.mW).physical_power, 0.003)
    with pytest.raises(pint.DimensionalityError):
        modes.normalized(power=1 * units.volt)
    with pytest.raises(pint.DimensionalityError):
        fem.solve_vector_modes(space=space, wavelength=2 * units.s, target_index=0.92, refractive_index=1)
    with pytest.raises(pint.DimensionalityError):
        fem.fiber_mesh(core_radius=2 * units.um, outer_radius=3 * units.K)


def test_integrate_units():
    """Verify both a volume heat source and surface flux on a micrometre box."""
    space = fem.box_mesh(size=[1, 2, 3] * units.um, shape=(2, 2, 2))
    source = np.ones(len(space.points)) * units.mW / units.um**3
    assert space.integrate_quantity(values=source).to("mW").magnitude == pytest.approx(6)
    flux = np.ones((len(space.points), 2)) * units.mW / units.um**2
    np.testing.assert_allclose(
        space.integrate_quantity(values=flux, boundary=True).to("mW").magnitude,
        [22, 22],
    )
    with pytest.raises(pint.DimensionalityError):
        space.integrate_quantity(values=flux).to("W")
    with pytest.raises(ValueError):
        space.integrate_quantity(values=source[:-1])


def test_quantity_feedback():
    """Response magnitudes must match the declared output dimension."""
    model = fem.CoupledSystem(
        responses={"power": lambda *_: 250 * units.mW},
        dependencies={"power": {}},
        units={"power": "W"},
    )
    assert model.solve(initial={"power": 1 * units.kW}).fields["power"] == pytest.approx(0.25)
    with pytest.raises(pint.DimensionalityError):
        model.solve(initial={"power": 2 * units.V})
    bad = fem.CoupledSystem(
        responses={"power": lambda *_: 250 * units.A},
        dependencies={"power": {}},
        units={"power": "W"},
    )
    with pytest.raises(pint.DimensionalityError):
        bad.solve(initial={"power": 0.0})


def test_dispersion_units():
    """Recover a constant group index regardless of input length scale."""
    wavelengths = np.array([1500, 1550, 1600]) * units.nm
    indices = np.full(3, 1.45) * units.dimensionless
    np.testing.assert_allclose(fem.group_index(wavelengths=wavelengths, effective_indices=indices), 1.45, rtol=1e-10)
    with pytest.raises(pint.DimensionalityError):
        fem.group_index(wavelengths=wavelengths, effective_indices=indices * units.m)
