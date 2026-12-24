"""Vector Bloch eigenvalues, modal fields and periodic material checks."""

import numpy as np
import pytest
from OptiFEM import solve_bloch_3d


def test_uniform_oblique_dispersion():
    """Both transverse waves have c|k|/n and a positive translation phase."""
    periods = np.array([1.2, 0.8, 1.1]) * 1e-6
    vector = np.array([0.15, -0.23, 0.1])
    result = solve_bloch_3d(periods=periods, permittivity=2.25, wavevectors=[vector, -vector, [0, 0, 0]])
    wave = vector / periods
    np.testing.assert_allclose(result.frequency[:2, :2], 299792458 * np.linalg.norm(wave) / 1.5, rtol=1e-12)
    np.testing.assert_array_equal(result.frequency[2, :2], 0)
    assert result.residual.max() < 1e-12
    for band in range(2):
        electric, magnetic = result.fields(index=0, band=band, positions=np.vstack((np.zeros(3), np.diag(periods))))
        for field in (electric, magnetic):
            np.testing.assert_allclose(field[1:], np.exp(2j * np.pi * vector[:, None]) * field[0], atol=1e-9)
            np.testing.assert_allclose(field @ (wave / np.linalg.norm(wave)), 0, atol=1e-9)
        np.testing.assert_allclose(np.cross(wave, electric) / result.frequency[0, band], 1.25663706212e-6 * magnetic, atol=1e-14)
    with pytest.raises(ValueError, match="nonzero"):
        result.fields(index=2, band=0, positions=[[0, 0, 0]])


def test_bragg_edge():
    """Equal widths n=1,2 give cos(pi f a/c)=2/3 at the lower X edge."""
    reference = np.arccos(2 / 3) / np.pi
    errors = []
    for cutoff in (1, 2, 3):
        result = solve_bloch_3d(periods=[1] * 3, permittivity=np.array([1.0, 4.0])[:, None, None], wavevectors=[[0.5, 0, 0]], cutoff=cutoff)
        errors.append(abs(result.frequency[0, 0] / 299792458 / reference - 1))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.02


def test_asymmetric_reciprocity():
    """Translation and time reversal preserve a genuinely 3D spectrum."""
    material = np.random.default_rng(42).uniform(1, 7, (5, 6, 7))
    k = np.array([0.12, 0.21, -0.37])
    args = dict(periods=[1.0, 1.5, 2.0], wavevectors=[k, -k])
    result = solve_bloch_3d(permittivity=material, **args)
    moved = solve_bloch_3d(permittivity=np.roll(material, 1, axis=1), **args)
    np.testing.assert_allclose(result.frequency[0], result.frequency[1], rtol=1e-11)
    np.testing.assert_allclose(result.frequency, moved.frequency, rtol=1e-11)


@pytest.mark.parametrize("invalid", [dict(permittivity=-1), dict(permittivity=1 + 1j), dict(cutoff=0), dict(wavevectors=[[1, 0, 0]]), dict(periods=[1, 1, np.nan])])
def test_invalid_periodic_inputs(invalid):
    """Reject lossy materials and malformed lattices."""
    with pytest.raises(ValueError):
        solve_bloch_3d(**(dict(periods=[1] * 3, permittivity=1, wavevectors=[[0] * 3]) | invalid))


def test_grid_fields():
    """Voxel FFT must reproduce direct complex fields even for aliased harmonics."""
    medium = np.arange(1, 25).reshape(2, 3, 4)
    result = solve_bloch_3d(periods=[1, 2, 3], permittivity=medium, wavevectors=[[0.31, 0.2, -0.13]], cutoff=2)
    positions = (np.indices(medium.shape).reshape(3, -1).T + 0.5) / medium.shape * result.periods
    grid = result.fields(index=0, band=3)
    direct = result.fields(index=0, band=3, positions=positions)
    for field, samples in zip(grid, direct):
        np.testing.assert_allclose(field.reshape(-1, 3), samples, atol=1e-10)
