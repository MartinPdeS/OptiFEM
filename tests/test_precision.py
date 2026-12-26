"""Small optical observables that require independent accuracy controls."""

import numpy as np
import pytest
import OptiFEM as fem


def test_splitting_controls_refinement():
    """Require the absolute gap to settle on two successive curved meshes."""
    guide = fem.Waveguide(size=(6e-6, 5e-6), background=1.44)
    guide.add_ellipse(name="core", position=(0.12e-6, 0), radii=(1.1e-6, 0.85e-6), material=1.5)
    options = dict(wavelength=1.55e-6, target_index=1.47, count=2, order=2, curved=True, resolutions=[8, 12, 16, 20], index_tolerance=1, minimum_overlap=0, domain_factor=None, stop_when_stable=True)
    strict = guide.verify(**options, splitting_tolerance=1e-15)
    assert not strict.converged and len(strict.checks) == 3
    assert strict.modes.space.cells.shape[1] == 6
    assert all(check.splitting_change > 1e-15 for check in strict.checks)
    loose = guide.verify(**options, splitting_tolerance=1e-2)
    assert loose.converged and len(loose.checks) == 2


def test_avoided_crossing():
    """Resolve the exchange of polarization in a two-state Hermitian problem."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(1, 1))

    def solve(*, wavelength):
        """Return synthetic eigenvectors at one wavelength in metres."""
        offset = (wavelength - 1.55e-6) / 1e-8
        values, vectors = np.linalg.eigh([[offset, 0.05], [0.05, -offset]])
        fields = np.zeros((len(mesh.cells), 3, 2), complex)
        fields[:, :2] = vectors
        return fem.VectorModes(effective_indices=1.5 + values.astype(complex) * 0.001, electric=fields, magnetic=fields, residuals=np.zeros(2), wavelength=wavelength, space=mesh)

    grid = [1.54e-6, 1.56e-6]
    with pytest.raises(RuntimeError, match="Unresolved"):
        fem.adaptive_mode_sweep(solve=solve, wavelengths=grid, max_depth=0)
    modes = fem.adaptive_mode_sweep(solve=solve, wavelengths=grid, max_depth=10)
    assert len(modes) > 3
    assert all(m.effective_indices[0].real < m.effective_indices[1].real for m in modes)
    assert all(m.tracking_confidence.min() >= 0.95 for m in modes[1:])


def test_nonuniform_dispersion():
    """Recover a known quadratic propagation constant including endpoints."""
    wavelengths = np.array([1510, 1525, 1540, 1550, 1558, 1580]) * 1e-9
    omega = 2 * np.pi * 299792458 / wavelengths
    curvature = -2.2e-26
    indices = 1.46 + 299792458 * curvature * (omega - omega[3]) ** 2 / (2 * omega)
    velocity, beta2 = fem.dispersion(wavelengths=wavelengths, effective_indices=indices)
    np.testing.assert_allclose(velocity, 1 / (1.46 / 299792458 + curvature * (omega - omega[3])), rtol=1e-10)
    np.testing.assert_allclose(beta2, curvature, rtol=1e-6)


def test_cubic_vector_accuracy():
    """Recover sixth order index convergence on straight and elevated TE10 meshes."""
    errors = []
    for divisions in (2, 4, 8):
        mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(2 * divisions, divisions))
        options = dict(wavelength=1.55e-6, target_index=0.92, refractive_index=1, order=3, rtol=1e-11)
        modes = fem.solve_vector_modes(space=mesh, **options)
        mapped = fem.solve_vector_modes(space=mesh.quadratic(), **options)
        np.testing.assert_allclose(mapped.effective_indices, modes.effective_indices, rtol=1e-10)
        errors.append(abs(modes.effective_indices[0] - np.sqrt(1 - (1.55 / 4) ** 2)))
    assert np.all(np.diff(np.log2(errors)) < -5.3), errors
    np.testing.assert_allclose(modes.effective_area, 4e-12 / 3, rtol=1e-5, atol=0)
