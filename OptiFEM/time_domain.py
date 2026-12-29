"""Periodic 3D electromagnetic Yee grid with time-domain sources."""

import numpy as np
from .core.arrays import _magnitude, _real


def yee_pulse(*, spacing, permittivity, steps, electric=None, current=None, waveform=None, probes=(), stride=1, courant=0.9) -> dict[str, object]:
    """Advance periodic, lossless, nonmagnetic Maxwell fields on a Yee grid.

    Parameters
    ----------
    spacing : float or sequence of three floats
        Grid spacings in metres.
    permittivity : array_like
        Positive relative permittivity (nx, ny, nz), or per electric edge
        (nx, ny, nz, 3). Scalar grids are shared by all three components.
    steps : int
        Number of updates.
    electric : array_like, optional
        Initial electric field (nx, ny, nz, 3) in V/m. Magnetic field
        starts at zero at minus half a time step.
    current, waveform : array_like, optional
        Impressed current density with electric field shape in A/m² and
        dimensionless samples (steps,) at half steps. Both are required
        for a driven pulse.
    probes : sequence
        Tuples (i,j,k,component) indexing electric edges, zero based.
    stride : int
        Save one trace sample per stride, starting with the initial state.
    courant : float
        Fraction of the 3D stability limit, strictly between zero and one.

    Returns
    -------
    dict
        Final electric and magnetic fields in V/m and A/m, step dt in s,
        times (samples,), traces (samples,probes) and complex one-sided
        unnormalized DFT (frequencies,probes) with frequency in Hz.
        Magnetic samples lag electric samples by half a step. Boundaries
        wrap in each axis, so outgoing pulses eventually reenter.
    """
    spacing = _magnitude(spacing, "m")
    permittivity = _magnitude(permittivity, "dimensionless")
    electric = _magnitude(electric, "V/m")
    current = _magnitude(current, "A/m**2")
    waveform = _magnitude(waveform, "dimensionless")
    epsilon = _real(values=permittivity, name="permittivity")
    if epsilon.ndim == 3:
        epsilon = epsilon[..., None]
    if epsilon.ndim != 4 or epsilon.shape[-1] not in (1, 3) or min(epsilon.shape[:3]) < 2 or epsilon.min() <= 0:
        raise ValueError("Provide positive permittivity on a 3D grid")
    shape = (*epsilon.shape[:3], 3)
    delta = np.broadcast_to(_real(values=spacing, name="spacing"), (3,))
    if np.any(delta <= 0) or not 0 < courant < 1 or type(steps) is not int or type(stride) is not int or not 1 <= stride <= steps:
        raise ValueError("Check positive spacing, steps, stride and Courant fraction")
    field = np.zeros(shape) if electric is None else _real(values=electric, name="electric").copy()
    if field.shape != shape or (current is None) != (waveform is None):
        raise ValueError("Check electric grid and supply both current and waveform")
    if current is not None:
        source = _real(values=current, name="current")
        signal = _real(values=waveform, name="waveform")
        if source.shape != shape or signal.shape != (steps,):
            raise ValueError("Use one current per edge and one waveform sample per step")
    indices = np.asarray(probes)
    if indices.shape == (0,):
        indices = np.empty((0, 4), int)
    if indices.ndim != 2 or indices.shape[1] != 4 or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= shape):
        raise ValueError("Expected valid electric edge probes")
    magnetic = np.zeros_like(field)
    speed = 299792458.0
    impedance = 376.730313668
    dt = courant * np.sqrt(epsilon.min()) / (speed * np.linalg.norm(1 / delta))
    if not 0 < dt < np.inf:
        raise ValueError("Invalid time step")
    samples = np.empty((steps // stride + 1, len(indices)))
    samples[0] = field[tuple(indices.T)]
    # Store Z0 H to give both updates the same vacuum wave speed.
    for step in range(steps):
        for axis in range(3):
            j, k = (axis + 1) % 3, (axis + 2) % 3
            scale = speed * dt / delta[axis]
            magnetic[..., j] += scale * (np.roll(field[..., k], -1, axis) - field[..., k])
            magnetic[..., k] -= scale * (np.roll(field[..., j], -1, axis) - field[..., j])
        for axis in range(3):
            j, k = (axis + 1) % 3, (axis + 2) % 3
            scale = speed * dt / delta[axis]
            field[..., j] -= scale * (magnetic[..., k] - np.roll(magnetic[..., k], 1, axis)) / epsilon[..., j % epsilon.shape[-1]]
            field[..., k] += scale * (magnetic[..., j] - np.roll(magnetic[..., j], 1, axis)) / epsilon[..., k % epsilon.shape[-1]]
        if current is not None:
            field -= speed * dt * impedance * signal[step] * source / epsilon
        if (step + 1) % stride == 0:
            samples[(step + 1) // stride] = field[tuple(indices.T)]
    if not np.isfinite(field).all() or not np.isfinite(magnetic).all():
        raise FloatingPointError("Nonfinite time-domain fields")
    return dict(electric=field, magnetic=magnetic / impedance, dt=float(dt), time=np.arange(len(samples)) * stride * dt, traces=samples, frequency=np.fft.rfftfreq(len(samples), stride * dt), spectrum=np.fft.rfft(samples, axis=0))
