"""Flow focusing and particle dynamics validation in SI units."""

import numpy as np
import pytest
import OptiFEM as fem


def test_event_interpolation():
    """A plane between samples and an early outlet exit both need substep timing."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(5, 4, 4))
    velocity = np.broadcast_to([1.0, 0.0, 0.0], mesh.points.shape)
    paths = fem.trace_particles(mesh=mesh, velocity=velocity, seeds=[[0.2, 0.3, 0.5], [0.4, 0.4, 0.7]], duration=1.5, steps=6, release=[1, 0])
    events = fem.crossing_events(paths=paths, plane=0.95)
    np.testing.assert_array_equal(events["particle"], [1, 0])
    np.testing.assert_allclose(events["time"], [0.55, 1])
    np.testing.assert_allclose(events["velocity"], [[1, 0, 0]] * 2, atol=1e-12)
    signal = fem.beam_signal(paths=paths, center=[0.4, 0.4, 0.7], waist=[1.0, 1.0, 1.0])
    assert signal[0] == pytest.approx(1) and signal[-1] == 0
    assert len(fem.crossing_events(paths=paths, plane=2)["time"]) == 0


def test_stokes_settling():
    """Check polydisperse drag, relaxation from rest and buoyancy."""
    mesh = fem.rectangle_mesh(size=(0.01, 0.01), shape=(8, 8))
    sizes = np.array([50, 100]) * 1e-6
    origins = np.array([[0.002, 0.007], [0.005, 0.007]])
    duration = 0.01
    paths = fem.trace_particles(mesh=mesh, velocity=np.zeros_like(mesh.points), seeds=origins, duration=duration, steps=40, diameter=sizes, particle_density=1200, fluid_density=1000, gravity=[0, -9.81], force=lambda **kwargs: [1e-12, 0], initial_velocity=[0, 0])
    tau = 1200 * sizes**2 / 0.018
    effective = duration - tau * (1 - np.exp(-duration / tau))
    delta = paths["positions"][-1] - origins
    np.testing.assert_allclose(delta[:, 1], -9.81 * (200 / 1200) * tau * effective, rtol=1e-9)
    np.testing.assert_allclose(delta[:, 0], effective * 1e-12 / (3 * np.pi * 0.001 * sizes), atol=1e-15)


def test_brownian_variance():
    """Five percent spans over three standard errors of each variance."""
    mesh = fem.rectangle_mesh(size=(0.01, 0.01), shape=(8, 8))
    seeds = np.full((12000, 2), 0.005)
    paths = fem.trace_particles(mesh=mesh, velocity=np.zeros_like(mesh.points), seeds=seeds, duration=0.1, steps=4, diameter=1e-6, temperature=300, seed=310)
    expected = 2 * 1.380649e-23 * 300 * 0.1 / (3 * np.pi * 1e-3 * 1e-6)
    np.testing.assert_allclose((paths["positions"][-1] - seeds).var(0), expected, rtol=0.05)


def test_rectangular_duct():
    """Open duct conserves volume and uniform temperature in 3D startup."""
    mesh = fem.box_mesh(size=(300e-6, 100e-6, 60e-6), shape=(8, 5, 4))
    result = fem.flow_cell(mesh=mesh, speed=0.002, viscosity=0.001, density=1000, steps=3, duration=0.02, wall_temperature=302, inlet_temperature=302)
    assert result["imbalance"] < 1e-7 and result["drop"] > 0
    np.testing.assert_allclose(result["scalar"], 302.0, rtol=1.0e-9)


def test_sheath_refinement():
    """Compare span on three grids and the no-sheath limit."""
    widths = []
    for level in range(3):
        data = fem.sheath_study(sample_rate=2e-12, sheath_rates=[2e-12] * 2, level=level)
        assert data["imbalance"] < 1e-8
        assert data["outlet"] == pytest.approx(6e-12, abs=1e-20)
        assert len(data["events"]["time"]) == 27
        widths.append(data["width"])
    assert abs(widths[2] - widths[1]) < 0.05 * widths[2] < abs(widths[1] - widths[0])
    wide = fem.sheath_study(sample_rate=2e-12, sheath_rates=[0.0, 0.0])
    assert wide["width"] > 2.5 * widths[-1]


def test_pressure_constrained_design():
    """Exclude high pressure designs, including perturbed settings."""
    design = fem.design_focus(sample_rate=2e-12, candidates=[[1e-12] * 2, [3e-12] * 2], target=50e-6, max_drop=1.4, offsets=[0.05])
    assert design["best"] == 0 and design["evaluations"] == 8
    assert not design["scores"][1]["feasible"]


def test_swept_section():
    """Verify volume, exterior area and pressure loss with a graded depth grid."""
    section = fem.rectangle_mesh(size=(0.0004, 0.0001), shape=(12, 6))
    mesh = fem.extrude_channel(section=section, depth=60e-6, layers=4, grading=1.3)
    assert mesh.measures.sum() == pytest.approx(2.4e-12, abs=1e-23)
    assert mesh.boundary_measures.sum() == pytest.approx(1.4e-7, abs=1e-17)
    assert len(mesh.cells) == 12 * len(section.cells)
    run = fem.flow_cell(mesh=mesh, speed=0.002, viscosity=0.001, density=1000)
    assert run["drop"] > 0.64 and run["imbalance"] < 1e-8


def test_detector():
    """Compare integrated Mie power to the optical total and Rayleigh limit."""
    paths = dict(positions=np.zeros((3, 1, 3)), release=np.array([0]), stop=np.array([1.0]), time=np.array([0.0, 0.001, 0.003]))
    base = dict(paths=paths, wavelength=500e-9, medium_index=1, particle_index=1.5, center=[0] * 3, power=0.001)
    for x in [0.02, 2, 25]:
        radius = x * base["wavelength"] / (2 * np.pi)
        r = fem.cytometer(**base, diameter=2 * radius, angle=(0, 180))
        assert r["collected"] == pytest.approx(r["total"], rel=1e-9, abs=0)
        assert r["expected"][1] == pytest.approx(2 * r["expected"][0])
        q = r["total"] / (np.pi * radius**2)
        if x == 0.02:
            assert q == pytest.approx(8 / 3 * x**4 * (1.25 / 4.25) ** 2, rel=0.001, abs=0)
        if x == 2:
            assert q == pytest.approx(1.79841816, rel=1e-7)
