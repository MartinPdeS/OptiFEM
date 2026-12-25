"""Independent limits and balances for the device studies."""

import numpy as np
import pytest
from OptiFEM import box_mesh, solve_scattering_3d, rectangle_mesh, ThermalSolver, CurrentSolver, Waveguide
from OptiFEM.feedback import electrothermal
from OptiFEM.experiments import response


def test_feedback():
    """Uniform heating with axial sinks has an exact parabolic temperature."""
    mesh = rectangle_mesh(size=(1, 1), shape=(12, 12))
    electrical = CurrentSolver(mesh=mesh, conductivity=2)
    heat = ThermalSolver(mesh=mesh, conductivity=1)
    for side, voltage in [("x_min", 0), ("x_max", 4)]:
        electrical.set_voltage(boundary=side, voltage=voltage)
        heat.set_temperature(boundary=side, temperature=293.15)
    uncoupled = electrothermal(electrical=electrical, thermal=heat, resistivity_slope=0)
    assert uncoupled.temperature.values.max() == pytest.approx(297.15, abs=1e-8)
    coupled = electrothermal(electrical=electrical, thermal=heat, resistivity_slope=0.02)
    assert coupled.current.dissipated_power < 32
    assert coupled.defects[-1] <= 1e-4
    np.testing.assert_allclose(-coupled.temperature.reactions.sum(), coupled.current.dissipated_power)
    assert not heat.source.any()
    np.testing.assert_equal(electrical.coefficient, 2)
    with pytest.raises(RuntimeError):
        electrothermal(electrical=electrical, thermal=heat, resistivity_slope=0.02, iterations=1)
    with pytest.raises(ValueError):
        electrothermal(electrical=electrical, thermal=heat, resistivity_slope=-1)


def test_device_limits():
    """Check resonance, extinction, heat balance, pull-in and transport limits."""
    np.testing.assert_allclose(response(study="mzi", x=[0, 0.5], y=1), [1, 0], atol=1e-14)
    assert response(study="switch", x=1.55e-6 / (2 * 1.86e-4 * 1e-3), y=1e-3) == pytest.approx(1)
    assert response(study="cavity", x=1.55e-6, y=100) == 1
    assert response(study="grin", x=np.pi / 2, y=1) == pytest.approx(0)
    assert response(study="mixer", x=0, y=1) == 0
    assert response(study="particle", x=1e8, y=24e-9) == pytest.approx(1)
    assert response(study="absorber", x=2e14, y=1) == 1
    assert response(study="bend", x=1.444e-3, y=0.004) == pytest.approx(0)
    gap = 2e-6
    displacement = response(study="mems", x=2, y=gap)
    assert displacement * (gap - displacement) ** 2 == pytest.approx(8.8541878128e-12 * 1e-8 * 2, abs=1e-30)
    with pytest.raises(ValueError, match="Pull-in"):
        response(study="mems", x=10, y=gap)
    assert response(study="coupler", x=1.55e-6 / 0.02, y=0.01) == pytest.approx(1)


def test_interface_spacing():
    """Feature refinement resolves a thin gap without changing domain area."""
    guide = Waveguide(size=(4, 2), background=1.4, resolution=8)
    for sign in (-1, 1):
        guide.add_rectangle(name=str(sign), width=1, height=1, position=(sign * 0.55, 0), material=2)
    mesh = guide.mesh(feature_resolution=3).space
    assert np.unique(mesh.points[np.abs(mesh.points[:, 0]) < 0.049, 0]).size >= 2
    assert mesh.measures.sum() == pytest.approx(8)


def test_cell_absorption():
    """Only lossy material deposits power under plane-wave excitation."""
    mesh = box_mesh(size=(2, 2, 2), shape=(6, 6, 6))
    inside = np.max(abs(mesh.points[mesh.cells].mean(axis=1) - 1), axis=1) < 0.35
    result = solve_scattering_3d(mesh=mesh, wavelength=1, pml_depth=1 / 3, permittivity=np.where(inside, 1.44 + 0.02j, 1))
    assert np.all(result.cell_absorption[inside] > 0)
    assert not result.cell_absorption[~inside].any()
    assert result.cell_absorption.sum() == pytest.approx(result.absorption)


def test_fitted_disk_refinement():
    """Check fitted circle area and conservation of the enclosing square."""
    errors = []
    for resolution in (32, 64, 128):
        guide = Waveguide(size=(2, 2), background=1.4, resolution=resolution)
        guide.add_ellipse(name="core", radii=(0.45, 0.45), position=(0, 0), material=2)
        mesh = guide.mesh(fit_interfaces=True, region_operations=["layer"], max_triangles=50000)
        assert mesh.space.measures.sum() == pytest.approx(4.0, abs=1e-11)
        errors.append(abs(mesh.space.measures[mesh.labels == 1].sum() / (np.pi * 0.45**2) - 1))
    assert errors[2] < 2e-4
    assert errors[2] < errors[1] < errors[0]
