"""Independent optical and geometric controls for plane-wave scattering."""

import numpy as np
import pytest
from OptiFEM import FreeSpaceResult, box_mesh, solve_scattering_3d


@pytest.mark.parametrize(("order", "local"), [(1, False), (2, False), (2, True)])
def test_oblique_wave(order, local):
    """Check transversality, power balance and invariance to longitudinal input."""
    # Two PML cells per side. The global quadratic solve uses a
    # smaller system with one central brick for the inclusion.
    intervals = 5 if order == 2 and not local else 8
    mesh = box_mesh(size=[2e-6] * 3, shape=[intervals + 1] * 3)
    centers = mesh.points[mesh.cells].mean(1)
    inclusion = np.max(abs(centers - 1e-6), axis=1) < (0.25e-6 if intervals == 8 else 0.2e-6)
    parameters = dict(mesh=mesh, wavelength=1.5e-6, permittivity=np.where(inclusion, 1.1**2, 1.0), pml_depth=4e-6 / intervals, order=order, local_order=local, direction=[1, 1, 1], angular_order=8)
    result = solve_scattering_3d(**parameters, polarization=[1, -1, 0])
    assert result.scattering > 0
    assert result.absorption == 0
    assert result.residual < 1e-10
    assert result.weights.sum() == pytest.approx(4 * np.pi)
    np.testing.assert_allclose((result.directions * result.amplitude).sum(axis=1), 0, atol=1e-20)
    assert result.extinction == pytest.approx(result.scattering, rel=0.12, abs=0)
    rotated = solve_scattering_3d(**parameters, polarization=[2, 0, 1])
    np.testing.assert_allclose(result.scattered, rotated.scattered, atol=1e-10)


def test_empty_background():
    """A plane wave in a uniform medium generates no radiation or loss."""
    mesh = box_mesh(size=[2e-6] * 3, shape=[5] * 3)
    parameters = dict(mesh=mesh, wavelength=1e-6, background_index=1.5, permittivity=2.25, pml_depth=5e-7)
    result = solve_scattering_3d(**parameters)
    assert result.scattering == result.absorption == result.extinction == 0
    assert not result.scattered.any()
    assert result.axial_torque(irradiance=1) == 0
    np.testing.assert_array_equal(result.radiation_force(irradiance=1), np.zeros(3))
    np.testing.assert_allclose(result.incident[:, 1], np.exp(3j * np.pi * mesh.points[mesh.cells].mean(1)[:, 0] / 1e-6))
    with pytest.raises(ValueError, match="parallel"):
        solve_scattering_3d(**parameters, polarization=[1, 0, 0])
    with pytest.raises(ValueError, match="PML"):
        solve_scattering_3d(**(parameters | dict(permittivity=1)))


def test_circular_superposition():
    """Verify the complex source, observation frame and optical theorem."""
    mesh = box_mesh(size=[2e-6] * 3, shape=[7] * 3)
    centers = mesh.points[mesh.cells].mean(1)
    particle = np.max(abs(centers - 1e-6), axis=1) < 1e-6 / 3
    settings = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=2e-6 / 3, permittivity=np.where(particle, (1.2 + 0.02j) ** 2, 1.0), angular_order=6)
    along_y = solve_scattering_3d(**settings)
    along_z = solve_scattering_3d(**settings, polarization=[0, 0, 1])
    circular = solve_scattering_3d(**settings, ellipticity=45)
    np.testing.assert_allclose(circular.scattered, (along_y.scattered + 1j * along_z.scattered) / np.sqrt(2), atol=1e-10)
    np.testing.assert_allclose(circular.directions, along_y.directions)
    assert circular.extinction == pytest.approx((along_y.extinction + along_z.extinction) / 2, rel=1e-8, abs=0)


@pytest.mark.parametrize("mode", [-2, 1, 3])
def test_angular_momentum_channels(mode):
    """An azimuthal harmonic carries mode times the radiated power over omega."""
    order = 6
    cosine, weights = np.polynomial.legendre.leggauss(order)
    angles = np.arange(2 * order) * np.pi / order
    azimuth = np.tile(angles, order)
    height = np.repeat(cosine, 2 * order)
    radius = np.sqrt(1 - height**2)
    rays = np.column_stack((radius * np.cos(azimuth), radius * np.sin(azimuth), height))
    transverse = np.column_stack((-np.sin(azimuth), np.cos(azimuth), np.zeros_like(azimuth)))
    result = FreeSpaceResult(
        incident=np.zeros((1, 3)),
        scattered=np.zeros((1, 3)),
        directions=rays,
        amplitude=transverse * np.exp(1j * mode * azimuth[:, None]),
        weights=np.repeat(weights, 2 * order) * np.pi / order,
        scattering=4 * np.pi,
        absorption=0,
        cell_absorption=np.zeros(1),
        extinction=4 * np.pi,
        unknowns=1,
        residual=0,
        direction=(0, 0, 1),
        wavelength=1e-6,
        angular_extinction=0,
    )
    assert result.axial_torque(irradiance=299792458.0) == pytest.approx(-2e-6 * mode, abs=1e-18)
