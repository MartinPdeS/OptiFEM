"""Lossy-mode projection against independently evaluated reciprocity products."""

from dataclasses import replace
import numpy as np
import pytest
import OptiFEM as fem


def test_complex_reciprocity():
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(1, 1))
    e = np.zeros((2, 3, 1), complex)
    e[:, 0] = 1
    h = np.zeros_like(e)
    h[:, 1] = 1 + 1j
    mode = fem.VectorModes(np.array([1 + 1j]), e, h, np.zeros(1), 1.0, mesh)
    source = replace(mode, magnetic=h * (0.5j / (1 + 1j)))
    result = mode.decompose_lossy(other=source, mirror_z=True)
    expected = (1 + 1.5j) / (2 + 2j)
    np.testing.assert_allclose(result.coefficients, [[expected]])
    np.testing.assert_allclose(result.electric_error, abs(1 - expected))
    np.testing.assert_allclose(result.magnetic_error, abs(0.5j - (1 + 1j) * expected) / 0.5)
    reverse = replace(mode, effective_indices=-mode.effective_indices, electric=e * 2j, magnetic=-h * 2j)
    np.testing.assert_allclose(mode.decompose_lossy(other=source, backward=reverse).coefficients, [[expected]])
    with pytest.raises(ValueError, match="backward"):
        mode.decompose_lossy(other=source)
    with pytest.raises(ValueError, match="singular"):
        mode.decompose_lossy(other=source, backward=mode)
    with pytest.raises(ValueError, match="wavelength"):
        mode.decompose_lossy(other=replace(source, wavelength=2.0), mirror_z=True)


def test_absorbing_guide():
    mesh = fem.rectangle_mesh(size=(2e-6, 1.4e-6), shape=(9, 7))
    n = 1.5 + 0.002j
    modes = fem.solve_vector_modes(space=mesh, wavelength=1.55e-6, target_index=1.43, refractive_index=n, count=2, order=2)
    expected = np.sqrt(n**2 - (1.55 / (2 * np.array([2.0, 1.4]))) ** 2)
    np.testing.assert_allclose(np.sort_complex(modes.effective_indices), np.sort_complex(expected), rtol=2e-5)
    assert np.all(modes.loss_db_per_m > 0)
    scales = np.array([1 - 2j, -0.25j])
    incident = modes._transform(order=np.array([1, 0]), scale=scales)
    projection = modes.decompose_lossy(other=incident, mirror_z=True)
    np.testing.assert_allclose(projection.coefficients, [[0, -0.25j], [1 - 2j, 0]], atol=1e-10)
    assert max(projection.electric_error) < 1e-10 and max(projection.magnetic_error) < 1e-10
    duplicate = modes._transform(order=np.array([1, 1]), scale=scales)
    with pytest.raises(ValueError, match="singular"):
        duplicate.decompose_lossy(other=incident, mirror_z=True)


def test_transposed_tensor_guide():
    """Independent polar and axial field check in a tilted, gyrotropic guide."""
    mesh = fem.rectangle_mesh(size=(1e-6, 2e-6), shape=(5, 10))
    tensor = np.array([[2.25, 0.04j, 0.35], [-0.04j, 2.25, 0], [0.35, 0, 2.4]]) + 0.01j * np.eye(3)
    settings = dict(space=mesh, wavelength=1.55e-6, order=2, target_index=1.36, count=2)
    modes = fem.solve_vector_modes(**settings, permittivity=tensor)
    tests = fem.solve_backward_modes(**settings, permittivity=tensor)
    np.testing.assert_allclose(np.sort_complex(-tests.effective_indices), np.sort_complex(modes.effective_indices), rtol=1e-7)
    assert np.all(tests.physical_power < 0)
    w, e, h = modes._integration_fields()
    _, le, lh = tests._integration_fields()
    flux = np.einsum("qij,qik,q->jk", np.cross([0, 0, 1], le, axisb=1, axisc=1), h, w) - np.einsum("qij,qik,q->kj", np.cross([0, 0, 1], e, axisb=1, axisc=1), lh, w)
    order = np.argmin(abs(tests.effective_indices[:, None] + modes.effective_indices), axis=0)
    flux = flux[order]
    np.testing.assert_allclose(flux / np.diag(flux)[:, None], np.eye(2), atol=1e-6)
    result = modes.decompose_lossy(other=modes, backward=tests)
    np.testing.assert_allclose(result.coefficients, np.eye(2), atol=1e-10)
    for angle in (0.0, 0.6):
        bend = dict(settings, bend_radius=12e-6, bend_angle=angle, permittivity=tensor)
        forward = fem.solve_vector_modes(**bend)
        backward = fem.solve_backward_modes(**bend)
        adjoint = fem.solve_adjoint_modes(**bend)
        np.testing.assert_allclose(-backward.effective_indices, forward.effective_indices, rtol=1e-7)
        np.testing.assert_allclose(adjoint.effective_indices, forward.effective_indices.conj(), rtol=1e-7)
        assert np.all(backward.physical_power < 0) and np.all(adjoint.physical_power > 0)
        np.testing.assert_allclose(forward.decompose_lossy(other=forward, backward=backward).coefficients, np.eye(2), atol=1e-9)
