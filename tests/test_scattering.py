"""Independent optical and geometric controls for plane-wave scattering."""

import numpy as np
import pytest
from OptiFEM import box_mesh, solve_scattering_3d
from OptiFEM.builder import calculate

special = pytest.importorskip("scipy.special")


def test_sphere_mie():
    """Compare three independently computed areas with the Mie partial waves."""
    # Radius 0.2 µm, vacuum wavelength 1 µm, passive exp(-iωt) convention.
    orders = np.arange(1, 14)
    index = 1.2 + 0.01j
    size = 0.4 * np.pi
    internal = size * index
    regular = size * special.spherical_jn(orders, size)
    derivative = special.spherical_jn(orders, size) + size * special.spherical_jn(orders, size, True)
    outgoing = regular + 1j * size * special.spherical_yn(orders, size)
    outgoing_prime = derivative + 1j * (special.spherical_yn(orders, size) + size * special.spherical_yn(orders, size, True))
    inner = internal * special.spherical_jn(orders, internal)
    inner_prime = special.spherical_jn(orders, internal) + internal * special.spherical_jn(orders, internal, True)
    electric = (index * inner * derivative - regular * inner_prime) / (index * inner * outgoing_prime - outgoing * inner_prime)
    magnetic = (inner * derivative - index * regular * inner_prime) / (inner * outgoing_prime - index * outgoing * inner_prime)
    scattering = (2 * orders + 1) @ (abs(electric) ** 2 + abs(magnetic) ** 2) / (2 * np.pi)
    extinction = (2 * orders + 1) @ (electric + magnetic).real / (2 * np.pi)
    reference = np.array([scattering, extinction - scattering, extinction])
    errors = []
    for intervals in (3, 5):
        project = dict(format=3, physics="scattering", grid=[intervals] * 3, size=[1.2] * 3, wavelength=1, bg=dict(n=1, loss=0), items=[dict(kind="sphere", op="layer", center=[0] * 3, size=[0.4] * 3, mat=dict(n=index.real, loss=index.imag))])
        result = calculate(project=project, solve=True)
        areas = np.array([value for _, value in result["metrics"][:3]])
        errors.append(abs(areas / reference - 1))
        angular = np.asarray(result["farField"])
        assert angular[:, 3] @ angular[:, 4] == pytest.approx(areas[0])
        assert max(abs(np.asarray(result["points"])).ravel()) == pytest.approx(0.6)
        assert np.sum(result["volumes"]) == pytest.approx(1.2**3)
        assert len(result["fields"]) == 6
        np.testing.assert_allclose(result["fields"][4]["cellValues"], 1)
    assert np.all(errors[1] < errors[0])
    assert np.max(errors[1]) < 0.06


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
