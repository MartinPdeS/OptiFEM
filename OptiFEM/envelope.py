"""Single-mode nonlinear propagation in retarded time."""

import numpy as np
from .core.arrays import _magnitude, _numeric, _real


def propagate_envelope(*, pulse, interval, length, steps, dispersion, nonlinearity, gain=0.0, delayed=0.0, response=None, third_order=0.0, fourth_order=0.0, tolerance=None, max_trials=10000) -> np.ndarray:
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
    third_order, fourth_order : float
        Third and fourth derivatives of propagation constant with respect
        to angular frequency in s³/m and s⁴/m. Positive detuning Ω has
        time dependence exp(-iΩt).
    tolerance, max_trials : float or None, int
        Optional local relative L2 field error bound by step doubling.
        The initial step is length / steps. Limit accepted and rejected
        trials together. Check time sampling independently.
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
    third_order = _magnitude(third_order, "s**3/m")
    fourth_order = _magnitude(fourth_order, "s**4/m")
    gain = _magnitude(gain, "1/m")
    delayed = _magnitude(delayed, "dimensionless")
    field = _numeric(values=pulse, name="pulse")
    parameters = _real(values=[interval, length, dispersion, nonlinearity, gain, delayed, third_order, fourth_order], name="coefficients")
    if parameters.shape != (8,) or field.ndim != 1 or len(field) < 2 or min(interval, length) <= 0 or type(steps) is not int or steps < 1 or not 0 <= delayed <= 1:
        raise ValueError("Check time grid, length, steps and Raman fraction")
    if delayed:
        kernel = _real(values=response, name="response")
        if kernel.ndim != 1 or len(kernel) > len(field) or kernel.sum() <= 0:
            raise ValueError("Supply a finite causal response with positive integral")
        transfer = np.fft.rfft(kernel / kernel.sum(), n=len(field))
    step = length / steps
    omega = -2 * np.pi * np.fft.fftfreq(len(field), d=interval)
    phase = omega**2 * (dispersion / 2 + omega * (third_order / 6 + omega * fourth_order / 24))
    generator = gain / 4 + 0.5j * phase

    def advance(values, dz, half):
        values = np.fft.ifft(np.fft.fft(values) * half)
        power = abs(values) ** 2
        if delayed:
            power = (1 - delayed) * power + delayed * np.fft.irfft(np.fft.rfft(power) * transfer, n=len(values))
        values *= np.exp(1j * nonlinearity * power * dz)
        return np.fft.ifft(np.fft.fft(values) * half)

    if tolerance is None:
        half = np.exp(generator * step)
        for _ in range(steps):
            field = advance(field, step, half)
    else:
        if not 0 < tolerance < 1 or type(max_trials) is not int or max_trials < 1:
            raise ValueError("Check local tolerance and trial budget")
        remaining = length
        for _ in range(max_trials):
            step = min(remaining, step)
            half = np.exp(generator * (step / 2))
            coarse = advance(field, step, half * half)
            fine = advance(advance(field, step / 2, half), step / 2, half)
            error = np.linalg.norm(fine - coarse) / (3 * max(np.linalg.norm(fine), np.finfo(float).tiny))
            if not np.isfinite(error):
                raise FloatingPointError("Nonfinite local envelope error")
            if error <= tolerance:
                field = fine
                remaining -= step
                if remaining <= 0:
                    break
            step *= np.clip(0.9 * (tolerance / max(error, 1e-30)) ** (1 / 3), 0.2, 2)
        else:
            raise RuntimeError("Envelope trial budget exhausted")
    if not np.isfinite(field).all():
        raise FloatingPointError("Nonfinite envelope, check gain and discretization")
    return field


def depleted_harmonic(*, pump, coupling, length, mismatch=0.0, harmonic=0j, samples=101, tolerance=1e-9):
    """Integrate lossless continuous-wave second-harmonic coupled modes.

    Input pump and harmonic amplitudes are power normalized in sqrt(W).
    Coupling is real in 1/(m sqrt(W)), mismatch is beta(2w)-2 beta(w)
    in rad/m. Return distances in m and both complex amplitudes in
    sqrt(W) on a uniform grid. The two modal powers sum to a constant.
    """
    from scipy.integrate import solve_ivp

    length = _magnitude(length, "m")
    coupling = _magnitude(coupling, "1/(m*W**0.5)")
    mismatch = _magnitude(mismatch, "1/m")
    inputs = _numeric(values=[_magnitude(pump, "W**0.5"), _magnitude(harmonic, "W**0.5")], name="amplitudes")
    params = _real(values=[length, coupling, mismatch, tolerance], name="parameters")
    if params.shape != (4,) or inputs.shape != (2,) or length <= 0 or type(samples) is not int or samples < 2 or not 1e-13 <= tolerance < 1:
        raise ValueError("Check amplitudes, length, sample count and tolerance")

    def exchange(z, fields):
        a, b = fields
        phase = np.exp(1j * mismatch * z)
        return 1j * coupling * np.array([a.conjugate() * b * phase, a * a * phase.conjugate()])

    result = solve_ivp(exchange, (0, length), inputs.astype(complex), method="DOP853", t_eval=np.linspace(0, length, samples), rtol=tolerance, atol=tolerance * max(np.linalg.norm(inputs), 1e-30) * 0.01)
    if not result.success:
        raise RuntimeError(result.message)
    return result.t, result.y[0], result.y[1]


def pulse_spectrum(*, pulse, interval):
    """Return increasing detuning (Hz) and spectral energy density (J/Hz).

    Samples in sqrt(W) are spaced by interval (s). Positive detuning
    has negative phase slope in time. The discrete sum times frequency
    spacing equals the sampled time-domain energy.
    """
    field = _numeric(values=_magnitude(pulse, "W**0.5"), name="pulse")
    interval = _magnitude(interval, "s")
    if field.ndim != 1 or len(field) < 2 or not 0 < interval < np.inf:
        raise ValueError("Check time grid and pulse")
    frequency = np.fft.fftshift(np.fft.fftfreq(len(field), d=interval))
    density = abs(np.fft.fftshift(np.fft.ifft(field)) * len(field) * interval) ** 2
    return frequency, density
