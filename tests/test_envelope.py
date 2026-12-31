"""Spectral phase, local error control and pump depletion."""

import numpy as np
import pytest
from OptiFEM.envelope import propagate_envelope, depleted_harmonic


@pytest.mark.parametrize("omega", [-2, 2])
def test_phase(omega):
    t = np.arange(64) * np.pi / 32
    pulse = np.exp(-1j * omega * t)
    field = propagate_envelope(pulse=pulse, interval=t[1], length=2, steps=4, dispersion=0.2, third_order=0.3, fourth_order=0.4, nonlinearity=0)
    expected = 2 * (0.1 * omega**2 + 0.05 * omega**3 + 0.4 * omega**4 / 24)
    np.testing.assert_allclose(field, pulse * np.exp(1j * expected), atol=1e-12)


def test_adaptive():
    pulse = np.exp(-(np.linspace(-6, 6, 128, endpoint=False) ** 2))
    opts = dict(pulse=pulse, interval=12 / 128, length=1, dispersion=0.4, third_order=0.02, nonlinearity=2)
    reference = propagate_envelope(**opts, steps=4096)
    errors = []
    for tolerance in (1e-4, 1e-7):
        output = propagate_envelope(**opts, steps=1, tolerance=tolerance)
        errors.append(np.linalg.norm(output - reference) / np.linalg.norm(reference))
        assert np.linalg.norm(output) == pytest.approx(np.linalg.norm(pulse), rel=1e-11)
    assert errors[1] < errors[0] / 10 and errors[1] < 1e-4
    with pytest.raises(RuntimeError, match="budget"):
        propagate_envelope(**opts, steps=1, tolerance=1e-10, max_trials=1)


def test_depletion():
    z, a, b = depleted_harmonic(pump=2, coupling=0.5, length=3)
    np.testing.assert_allclose(a, 2 / np.cosh(z), atol=1e-8)
    np.testing.assert_allclose(b, 2j * np.tanh(z), atol=1e-8)
    _, a, b = depleted_harmonic(pump=2, coupling=0.5, length=3, mismatch=5, harmonic=0.5j)
    np.testing.assert_allclose(abs(a) ** 2 + abs(b) ** 2, 4.25, rtol=1e-8)


def test_spectrum():
    from OptiFEM.envelope import pulse_spectrum

    pulse = np.exp(-2j * np.pi * 3 * np.arange(128) / 128)
    frequency, density = pulse_spectrum(pulse=pulse, interval=1 / 128)
    assert frequency[np.argmax(density)] == 3
    assert density.sum() * (frequency[1] - frequency[0]) == pytest.approx(1, rel=1e-12)
