"""Single-mode nonlinear propagation in retarded time."""

import numpy as np
from .core.arrays import _magnitude, _numeric, _real


def propagate_envelope(*, pulse, interval, length, steps, dispersion, nonlinearity, gain=0.0, delayed=0.0, response=None) -> np.ndarray:
    """Propagate a periodic scalar pulse with a symmetric split-step Fourier scheme.

    Parameters
    ----------
    pulse : array_like
        Uniform complex samples in sqrt(W), in chronological order.
    interval, length : float
        Time spacing in seconds and distance in metres.
    steps : int
        Number of equal steps along the guide.
    dispersion : float
        Group velocity dispersion in s²/m.
    nonlinearity : float
        Kerr coefficient in 1/(W m).
    gain : float
        Unsaturated power gain in 1/m, negative for attenuation.
    delayed : float
        Raman fraction between zero and one.
    response : array_like, optional
        Real causal impulse samples from zero delay on the same grid.
        Normalized internally to unit discrete sum.

    Returns
    -------
    ndarray
        Output field in sqrt(W). Widen the time window to check wraparound.
    """
    pulse = _magnitude(pulse, "W**0.5")
    interval = _magnitude(interval, "s")
    length = _magnitude(length, "m")
    dispersion = _magnitude(dispersion, "s**2/m")
    nonlinearity = _magnitude(nonlinearity, "1/(W*m)")
    gain = _magnitude(gain, "1/m")
    delayed = _magnitude(delayed, "dimensionless")
    field = _numeric(values=pulse, name="pulse")
    parameters = _real(values=[interval, length, dispersion, nonlinearity, gain, delayed], name="coefficients")
    if parameters.shape != (6,) or field.ndim != 1 or len(field) < 2 or min(interval, length) <= 0 or type(steps) is not int or steps < 1 or not 0 <= delayed <= 1:
        raise ValueError("Check time grid, length, steps and Raman fraction")
    if delayed:
        kernel = _real(values=response, name="response")
        if kernel.ndim != 1 or len(kernel) > len(field) or kernel.sum() <= 0:
            raise ValueError("Supply a finite causal response with positive integral")
        transfer = np.fft.rfft(kernel / kernel.sum(), n=len(field))
    step = length / steps
    frequency = 2 * np.pi * np.fft.fftfreq(len(field), d=interval)
    half = np.exp((gain + 1j * dispersion * frequency**2) * step / 4)
    for _ in range(steps):
        field = np.fft.ifft(np.fft.fft(field) * half)
        power = abs(field) ** 2
        if delayed:
            power = (1 - delayed) * power + delayed * np.fft.irfft(np.fft.rfft(power) * transfer, n=len(field))
        field *= np.exp(1j * nonlinearity * power * step)
        field = np.fft.ifft(np.fft.fft(field) * half)
    if not np.isfinite(field).all():
        raise FloatingPointError("Nonfinite envelope, check gain and discretization")
    return field
