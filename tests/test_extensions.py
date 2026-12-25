"""Accuracy tests for coupled and time domain workflows."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.laboratory import run_experiment


@pytest.mark.parametrize(("study", "limit"), [("magnet", 0.01), ("resonance", 1), ("pulse", 0.001), ("channel", 0.01), ("duct", 0.00005)])
def test_lab_convergence(study, limit):
    """Compare the full sampled fields with the analytical references."""
    errors = run_experiment(study=study)["values"]
    assert errors[-1] < limit and errors[0] > 8 * errors[-1]


def test_yee():
    """An oblique periodic transverse mode obeys the 3D discrete dispersion law."""
    grid = np.indices((12, 10, 8))
    electric = np.zeros((12, 10, 8, 3))
    angle = 2 * np.pi * (grid[0] / 12 + grid[1] / 10)
    electric[..., 2] = np.cos(angle)
    options = dict(spacing=1e-7, permittivity=np.ones(grid.shape[1:]), electric=electric, steps=80, probes=[(0, 0, 0, 2)])
    result = fem.yee_pulse(**options)
    phase = 2 * np.arcsin(0.9 / np.sqrt(3) * np.hypot(np.sin(np.pi / 12), np.sin(np.pi / 10)))
    expected = np.cos((np.arange(81) + 0.5) * phase) / np.cos(phase / 2)
    np.testing.assert_allclose(result["traces"][:, 0], expected, atol=2e-13, rtol=0)
    driven = fem.yee_pulse(**(options | dict(electric=None, current=electric, waveform=np.eye(1, 80)[0])))
    assert driven["traces"][1, 0] == pytest.approx(-result["dt"] * 299792458 * 376.730313668)
    np.testing.assert_allclose(np.fft.irfft(driven["spectrum"][:, 0], n=81), driven["traces"][:, 0], atol=1e-16)
    with pytest.raises(ValueError):
        fem.yee_pulse(**options, courant=1)


def test_motion():
    """Check that the reported deformed configuration reproduces the optical solve."""
    mesh = fem.box_mesh(size=[2e-6] * 3, shape=[7] * 3)
    mask = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 0.27e-6
    settings = dict(pml_depth=2e-6 / 6, wavelength=1e-6, angular_order=6)
    result = fem.solve_photothermal(mesh=mesh, **settings, index=np.where(mask, 1.3 + 0.04j, 1), conductivity=1.5, irradiance=2e9, expansion=1e-5, moving_mesh=True)
    assert np.max(abs(mesh.points - result.optical_mesh.points)) > 1e-13
    ref = fem.solve_scattering_3d(mesh=result.optical_mesh, **settings, permittivity=result.index**2)
    assert ref.scattering == pytest.approx(result.optical.scattering, abs=0, rel=1e-10)
    assert -result.temperature.reactions.sum() == pytest.approx(ref.absorption * 2e9, rel=1e-6)


def test_rigid_cavity():
    """The first axial mode approaches half a wavelength over the length."""
    errors = []
    for n in (12, 24, 48):
        mesh = fem.rectangle_mesh(size=(1, 0.12), shape=(n, 4))
        frequency, mode, residual = fem.acoustic_resonance(space=mesh, speed=340, target=169)
        errors.append(abs(frequency - 170))
        assert residual < 1e-8
        assert abs(mesh.integral_weights() @ mode) < 1e-12
    assert errors[0] > 10 * errors[-1] and errors[-1] < 0.05


def test_particle_forces():
    """Compare integrated host stress against independent far-field momentum."""
    mesh = fem.box_mesh(size=[2.0e-6] * 3, shape=[13] * 3)
    x, y, z = mesh.points[mesh.cells].mean(1).T * 1e6 - 1.0
    labels = np.where((abs(y) < 0.21) & (abs(z) < 0.21) & (abs(abs(x) - 0.375) < 0.13), 1 + (x > 0), 0)
    options = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=0.25e-6, permittivity=np.where(labels, (1.2 + 0.12j) ** 2, 1.0), order=2, local_order=True, solver="fgmres", workers=2)
    result = fem.solve_scattering_3d(**options, particles=labels)
    assert set(result.particle_forces) == {1, 2}
    force = sum(result.particle_forces.values())
    reference = result.radiation_force(irradiance=1)
    assert np.linalg.norm(force - reference) < 0.05 * np.linalg.norm(reference)
    with pytest.raises(ValueError):
        fem.solve_scattering_3d(**options, particles=np.zeros_like(labels))


def test_enrichment():
    """Check that changing the space restarts the independent mesh evidence."""
    study = fem.verify_scattering(size=[400e-9] * 3, spacing=200e-9, wavelength=1.5e-6, pml_depth=400e-9, material=lambda *, points: np.where(np.max(abs(points), axis=1) < 200e-9, (1.15 + 0.02j) ** 2, 1.0), tolerance=1e-5, hp=True, max_cells=1500, workers=2, solver="fgmres")
    first, enriched = study["history"]
    assert first["element_order"] == 1 and enriched["element_order"] == 2
    assert enriched["cells"] == first["cells"] and enriched["change"] is None
    assert not study["passed"]
