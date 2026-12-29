"""Physical power projections for analytic and computed electromagnetic fields."""

from dataclasses import replace
import numpy as np
import pytest
import OptiFEM as fem


def test_nonorthogonal_basis():
    """Resolve a phase-shifted mixture of x and diagonal polarizations."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(1, 1))
    electric = np.zeros((2, 3, 2), complex)
    electric[:, 0, :] = [2, np.sqrt(2)]
    electric[:, 1, 1] = np.sqrt(2)
    magnetic = np.cross([0, 0, 1], electric, axisb=1, axisc=1)
    # Only half the square is physical. A large PML field must have no effect.
    electric[1] *= 100
    magnetic[1] *= 100
    modes = fem.VectorModes(
        np.ones(2),
        electric,
        magnetic,
        np.zeros(2),
        1.0,
        mesh,
        physical_cells=np.array([True, False]),
    )
    incident = replace(
        modes,
        electric=electric[:, :, 0:1] * 1j + electric[:, :, 1:2] * 2,
        magnetic=magnetic[:, :, 0:1] * 1j + magnetic[:, :, 1:2] * 2,
        effective_indices=np.ones(1),
        residuals=np.zeros(1),
    )
    result = modes.decompose(other=incident)
    np.testing.assert_allclose(result.amplitudes[:, 0], [1j, 2], atol=1e-13)
    np.testing.assert_allclose(result.projected_power, [5.0])
    assert result.condition == pytest.approx((1 + 1 / np.sqrt(2)) / (1 - 1 / np.sqrt(2)))
    # Destructive interference gives 2 - sqrt(2) W rather than 2 W.
    cancelling = replace(incident, electric=electric[:, :, :1] - electric[:, :, 1:], magnetic=magnetic[:, :, :1] - magnetic[:, :, 1:])
    projected = modes.decompose(other=cancelling)
    np.testing.assert_allclose(projected.amplitudes[:, 0], [1, -1], atol=1e-13)
    np.testing.assert_allclose(projected.projected_power, [2 - np.sqrt(2)])
    np.testing.assert_allclose(projected.projected_power, cancelling.physical_power)
    with pytest.raises(ValueError, match="independent"):
        modes.decompose(other=incident, rcond=0.2)
    duplicate = modes._transform(order=np.array([0, 0]), scale=np.ones(2))
    with pytest.raises(ValueError, match="independent"):
        duplicate.decompose(other=incident)
    with pytest.raises(ValueError):
        modes.decompose(other=replace(incident, magnetic=-incident.magnetic))
    with pytest.raises(ValueError):
        modes.normalized(power=np.nan)
    with pytest.raises(ValueError):
        replace(modes, magnetic=magnetic * np.nan).normalized()
    with pytest.raises(ValueError):
        modes.overlap(other=replace(modes, electric=np.zeros_like(electric)))


def test_vector_projection():
    """Retain phase and input power on a second-order quadrature mesh."""
    space = fem.rectangle_mesh(size=(2e-6, 2e-6), shape=(5, 5))
    modes = fem.solve_vector_modes(
        space=space,
        wavelength=1.55e-6,
        target_index=1.45,
        permittivity=np.array([1.5, 1.51, 1.5]) ** 2,
        order=2,
        count=2,
    )
    incident = modes.normalized()._transform(order=np.array([1, 0]), scale=np.array([1j, 2]))
    result = modes.decompose(other=incident)
    np.testing.assert_allclose(result.amplitudes, [[0, 2], [1j, 0]], atol=1e-10)
    np.testing.assert_allclose(result.projected_power, [1, 4])
