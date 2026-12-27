"""Independent vector guide references and power conventions."""

from dataclasses import replace
import numpy as np
import pytest
import OptiFEM as fem


def test_second_order_convergence():
    """Check fourth-order index convergence and the TE10 intensity area."""
    errors = []
    for divisions in (2, 4, 8):
        mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(2 * divisions, divisions))
        modes = fem.solve_vector_modes(
            space=mesh,
            wavelength=1.55e-6,
            target_index=0.92,
            refractive_index=1,
            order=2,
            rtol=1e-10,
        )
        errors.append(abs(modes.effective_indices[0] - np.sqrt(1 - (1.55 / 4) ** 2)))
    assert np.all(np.diff(np.log2(errors)) < -3.7)
    np.testing.assert_allclose(modes.effective_area, 4e-12 / 3, atol=0, rtol=0.001)
    scaled = modes.normalized(power=0.003)
    np.testing.assert_allclose(scaled.power, 0.003)
    np.testing.assert_allclose(scaled.effective_area, modes.effective_area, atol=0)
    shifted = scaled._transform(order=np.array([0]), scale=np.array([1j]))
    np.testing.assert_allclose(modes.coupling(other=shifted), [[1j]])
    with pytest.raises(ValueError):
        modes.normalized(power=0)
    with pytest.raises(ValueError):
        modes.coupling(other=replace(scaled, wavelength=1e-6))
    with pytest.raises(ValueError):
        fem.solve_vector_modes(
            space=mesh,
            wavelength=1.55e-6,
            target_index=0.92,
            refractive_index=1,
            order=4,
        )


def test_polarization_splitting():
    """Resolve orthogonal TE10 and TE01 in a square birefringent PEC guide."""
    mesh = fem.rectangle_mesh(size=(2e-6, 2e-6), shape=(8, 8))
    modes = fem.solve_vector_modes(
        space=mesh,
        wavelength=1.55e-6,
        target_index=1.45,
        permittivity=np.array([1.5, 1.51, 1.5]) ** 2,
        order=2,
        count=2,
    )
    expected = np.sqrt(np.array([1.5, 1.51]) ** 2 - (1.55 / 4) ** 2)
    order = np.argsort(modes.effective_indices.real)
    np.testing.assert_allclose(modes.effective_indices[order], expected, atol=2e-6, rtol=0)
    np.testing.assert_array_equal(np.argmax(abs(modes.electric).max(axis=0), axis=0)[order], [0, 1])
    np.testing.assert_allclose(modes.coupling(other=modes), np.eye(2), atol=1e-7)


def test_outgoing_slab():
    """Check TE leakage through two finite barriers against outgoing-wave matching."""
    reference = 3.195999519429679 + 0.002238974294788j
    # In micrometers, propagate the even core solution across a 0.2 µm barrier.
    vacuum = 2 * np.pi / 1.55
    transverse = vacuum * np.sqrt(3.48**2 - reference**2)
    decay = vacuum * np.sqrt(reference**2 - 1.44**2)
    field = np.cos(0.2 * transverse)
    derivative = -transverse * np.sin(0.2 * transverse)
    ratio = np.tanh(0.2 * decay)
    assert abs(decay * ratio * field + derivative - 1j * transverse * (field + ratio * derivative / decay)) < 1e-9
    for spacing, thickness, strength, buffer in [
        (25, 600, 4, 400),
        (25, 800, 4, 400),
        (25, 600, 3, 400),
        (25, 600, 4, 600),
        (50, 600, 4, 400),
    ]:
        half_width = 400 + buffer + thickness
        mesh = fem.rectangle_mesh(size=(2 * half_width * 1e-9, 100e-9), shape=(2 * half_width // spacing, 2))
        distance = abs(mesh.points[mesh.cells, 0].mean(axis=1) * 1e9 - half_width)
        index = np.where((distance > 200) & (distance < 400), 1.44, 3.48)
        modes = fem.solve_vector_modes(
            space=mesh,
            wavelength=1.55e-6,
            target_index=3.2,
            refractive_index=index,
            order=2,
            pml_thickness=(thickness * 1e-9, 0),
            pml_strength=strength,
        )
        np.testing.assert_allclose(modes.effective_indices.real, reference.real, atol=1.5e-5, rtol=0)
        np.testing.assert_allclose(modes.loss_db_per_m, 78833.640895, rtol=0.003)
        assert np.any(~modes.physical_cells)
        np.testing.assert_allclose(modes.normalized().physical_power, 1)


def test_group_and_dispersion():
    """Recover the derivatives of a quadratic propagation constant in SI units."""
    wavelengths = np.linspace(1.50e-6, 1.60e-6, 9)
    omega = 2 * np.pi * 299792458 / wavelengths
    beta = 1.5 * omega / 299792458 + 1e-26 * (omega - omega[4]) ** 2
    indices = beta * wavelengths / (2 * np.pi)
    groups = fem.group_index(wavelengths=wavelengths, effective_indices=indices)
    _, beta2 = fem.dispersion(wavelengths=wavelengths, effective_indices=indices)
    np.testing.assert_allclose(groups[4], 1.5)
    np.testing.assert_allclose(beta2, 2e-26, atol=0, rtol=1e-6)


def test_three_cell_permittivity():
    """Reject ambiguous diagonal versus tensor input before assembly."""
    space = fem.FunctionSpace(points=np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]) * 1e-6, cells=np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4]]))
    with pytest.raises(ValueError, match="Ambiguous permittivity"):
        fem.solve_vector_modes(space=space, wavelength=1e-6, target_index=1.2, permittivity=np.eye(3))
