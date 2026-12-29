"""Broadband vector-device analysis using exp(-i omega t) and unit-watt waves."""

from dataclasses import dataclass
import numpy as np
from .core.arrays import _magnitude, _real, _numeric
from .tracking import _assignment
from .resonator import MaxwellVolume
from .optimization import DesignResult, optimize_design


@dataclass(frozen=True)
class CompactCircuit:
    """Shared complex poles in Hz, residues in Hz and dimensionless direct scattering."""

    poles: np.ndarray
    residues: np.ndarray
    direct: np.ndarray
    relative_error: float
    band: tuple

    @property
    def quality(self):
        """Return loaded Q from the complex frequency poles."""
        return -self.poles.real / (2 * self.poles.imag)

    def evaluate(self, *, frequency):
        """Evaluate dimensionless S on real frequencies in Hz within the fitted band."""
        frequency = _magnitude(frequency, "Hz")
        f = _real(values=frequency, name="frequency")
        if np.any((f < self.band[0]) | (f > self.band[1])):
            raise ValueError("Stay inside the measured frequency band.")
        return self.direct + np.einsum("...p,pij->...ij", 1 / (f[..., None] - self.poles), self.residues)

    def transient(self, *, time, incident, carrier, initial=None):
        """Propagate complex port envelopes with exp(-2πi carrier t).

        Each incident row (sqrt W) is held over [time[i], time[i+1]).
        Return outgoing samples at those instants and the final pole-by-input
        state for continuation at the same instant and carrier. Use seconds
        and Hz, keeping occupied sidebands inside the fitted frequency band.
        The initial state defaults to rest. No periodic wraparound is used.
        """
        t = _real(values=_magnitude(time, "s"), name="time")
        f = _real(values=_magnitude(carrier, "Hz"), name="carrier")
        a = _numeric(values=_magnitude(incident, "W**0.5"), name="incident")
        if t.ndim != 1 or not t.size or np.any(np.diff(t) <= 0) or a.shape != (len(t), len(self.direct)):
            raise ValueError("Supply increasing sample times and one row of incident waves per time")
        if f.ndim or not self.band[0] <= f <= self.band[1] or np.any(self.poles.imag >= 0):
            raise ValueError("Require an in-band carrier and decaying poles")
        shape = (len(self.poles), a.shape[1])
        state = np.zeros(shape, complex) if initial is None else _numeric(values=initial, name="initial").astype(complex)
        if state.shape != shape:
            raise ValueError("Expected one state per pole and input")
        rate = -2j * np.pi * (self.poles - f)
        out = (a @ self.direct.T).astype(complex)
        for i in range(len(t)):
            if i:
                step = rate * (t[i] - t[i - 1])
                state = np.exp(step)[:, None] * state - 2j * np.pi * (np.expm1(step) / rate)[:, None] * a[i - 1]
            out[i] += np.einsum("pij,pj->i", self.residues, state)
        return out, state


def fit_circuit(*, frequency, scattering, count) -> CompactCircuit:
    """Extract a compact model and multiple loaded resonance Q factors.

    Parameters
    ----------
    frequency : array_like
        Distinct positive frequencies in Hz, at least 2*count+2 samples.
    scattering : array_like
        Complex S matrices (samples, ports, ports) with consistent reference planes.
    count : int
        Number of distinct simple poles. Use a narrow band with flat direct response.

    Returns
    -------
    CompactCircuit
        Joint rational least squares fit. Reject unstable, unresolved or out-of-band
        poles. Check held-out frequencies and passivity before circuit use.
    """
    frequency = _magnitude(frequency, "Hz")
    scattering = _magnitude(scattering, "dimensionless")
    f = _real(values=frequency, name="frequency")
    s = _numeric(values=scattering, name="scattering")
    if type(count) is not int or count < 1 or f.ndim != 1 or len(f) < 2 * count + 2 or np.any(f <= 0) or len(np.unique(f)) != len(f):
        raise ValueError("Resolve each pole with distinct positive frequency samples.")
    if s.ndim != 3 or s.shape[0] != len(f) or not s.shape[1] or s.shape[1] != s.shape[2] or not np.iscomplexobj(s):
        raise ValueError("Provide complex square scattering matrices, not intensities.")
    scale = np.ptp(f) / 2
    center = f.min() + scale
    x = (f - center) / scale
    samples = s.reshape(len(f), -1)
    powers = np.vander(x, count + 1, increasing=True)
    # Project out independent polynomial numerators before solving for
    # the shared monic denominator. This keeps the system narrow.
    q = np.linalg.qr(powers)[0]
    columns = []
    for power in powers.T:
        product = samples * power[:, None]
        columns.append((product - q @ (q.T @ product)).ravel())
    system = np.column_stack(columns[:-1])
    coefficients, _, rank, _ = np.linalg.lstsq(system, -columns[-1], rcond=1e-12)
    if rank < count or np.linalg.norm(system) < 1e-12 * np.linalg.norm(samples):
        raise ValueError("Insufficient independent resonance information.")
    roots = np.roots(np.r_[1, coefficients[::-1]])
    roots = roots[np.argsort(roots.real)]
    if not np.all((abs(roots.real) < 1) & (roots.imag < 0)):
        raise ValueError("Require decaying in-band poles. Check order and phase convention.")
    design = np.column_stack((np.ones(len(f)), 1 / (x[:, None] - roots)))
    fitted, _, rank, _ = np.linalg.lstsq(design, samples, rcond=1e-12)
    if rank != count + 1:
        raise ValueError("Unresolved coincident poles.")
    error = np.linalg.norm(design @ fitted - samples) / np.linalg.norm(samples)
    return CompactCircuit(center + scale * roots, scale * fitted[1:].reshape(count, *s.shape[1:]), fitted[0].reshape(s.shape[1:]), float(error), (f.min(), f.max()))


def port_sweep(*, mesh, wavelengths, permittivity, axis=2, minimum_overlap=0.7, return_beta=False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Follow propagating modes by normalized transverse electric overlap.

    Parameters
    ----------
    mesh : FunctionSpace
        Fixed tetrahedral device mesh.
    wavelengths : array_like
        Strictly increasing or decreasing vacuum wavelengths in metres.
    permittivity : callable
        Maps wavelength in metres to passive scalar or cellwise relative permittivity.
    axis : int
        Port normal coordinate.
    minimum_overlap : float
        Reject ambiguous branch changes below this overlap magnitude.

    return_beta : bool
        Also return tracked propagation constants in rad/m.

    Returns
    -------
    ndarray or tuple of ndarray
        Power-wave S matrices ordered as at the first wavelength. Reject mode
        count changes. Degenerate subspaces require a separately chosen basis.
    """
    wavelengths = _magnitude(wavelengths, "m")
    permittivity = _magnitude(permittivity, "dimensionless")
    values = _real(values=wavelengths, name="wavelength")
    if values.ndim != 1 or not values.size or np.any(values <= 0) or not (np.all(np.diff(values) > 0) or np.all(np.diff(values) < 0)) or not 0 < minimum_overlap <= 1:
        raise ValueError("Use positive monotone wavelengths and a valid overlap limit.")
    previous = []
    spectra = []
    propagation = []
    for wavelength in values:
        device = MaxwellVolume(mesh=mesh, permittivity=permittivity(wavelength), port_axis=axis)
        network = device.ports(wavelength=wavelength)
        order = []
        signs = []
        current = []
        for side, (vectors, weighted) in enumerate(device.port_profiles):
            norm = np.sqrt(np.sum(vectors * weighted, axis=0))
            profiles = vectors / norm
            indices = np.arange(len(norm))
            sign = np.ones(len(norm))
            if previous:
                if previous[side].shape != profiles.shape:
                    raise ValueError("Channel count changed across the band.")
                overlap = previous[side].T @ (weighted / norm)
                indices = _assignment(scores=abs(overlap))
                matched = overlap[np.arange(len(norm)), indices]
                if np.any(abs(matched) < minimum_overlap):
                    raise ValueError("Uncertain mode match. Reduce the wavelength step.")
                sign = np.sign(matched)
            current.append(profiles[:, indices] * sign)
            order.extend(indices + side * network.left_count)
            signs.extend(sign)
        spectra.append(network.scattering[np.ix_(order, order)] * np.outer(signs, signs))
        if return_beta:
            propagation.append(np.asarray(network.beta)[order])
        previous = current
    if return_beta:
        return np.stack(spectra), np.stack(propagation)
    return np.stack(spectra)


def polarization_block(*, scattering, incident, outgoing, input_basis=None, output_basis=None) -> np.ndarray:
    """Extract a Jones block in user-specified orthonormal polarization bases.

    Parameters
    ----------
    scattering : array_like
        Complex power-wave matrices (..., ports, ports).
    incident, outgoing : pair of int
        Ordered channel pairs representing calibrated orthogonal polarizations.
    input_basis, output_basis : array_like, optional
        Unitary 2 by 2 matrices with new basis vectors in columns.

    Returns
    -------
    ndarray
        Complex Jones transmission or reflection (..., 2, 2). The caller must
        establish that the pairs represent the same spatial mode.
    """
    s = _numeric(values=scattering, name="scattering")
    if s.ndim < 2 or s.shape[-2] != s.shape[-1]:
        raise ValueError("Expected square S matrices.")
    for pair in (incident, outgoing):
        ids = np.asarray(pair)
        if ids.shape != (2,) or ids.dtype.kind not in "iu" or ids.min() < 0 or ids.max() >= s.shape[-1] or ids[0] == ids[1]:
            raise ValueError("Choose distinct propagating channels.")
    first, last = [np.eye(2) if basis is None else _numeric(values=basis, name="basis") for basis in (input_basis, output_basis)]
    if any(basis.shape != (2, 2) or not np.allclose(basis.conj().T @ basis, np.eye(2), atol=1e-10, rtol=0) for basis in (first, last)):
        raise ValueError("Choose unitary polarization bases.")
    return last.conj().T @ s[..., list(outgoing), :][..., list(incident)] @ first


def optimize_volume_port(*, mesh, wavelengths, background, regions, initial, bounds, incident, outgoing, offsets=None, axis=2, iterations=10) -> DesignResult:
    """Maximize mean transmitted power in the worst sampled fabrication case.

    Parameters
    ----------
    mesh, wavelengths, background
        Fixed tetrahedral mesh, vacuum wavelengths (m) and background relative
        permittivity, scalar or cellwise. Keep leads fixed and mode order stable.
    regions : integer array_like
        One ID per cell. Use -1 for fixed and 0 through P-1 for design regions.
    initial, bounds, offsets
        Relative permittivities (P,), bounds (P,2) and optional additive errors (S,P).
    incident, outgoing, axis, iterations : int
        Input and output channels, port axis and optimization iteration limit.

    Returns
    -------
    DesignResult
        Worst sampled loss is one minus mean port power. The reciprocal
        derivative includes all vector components and internal reflections.
    """
    wavelengths = _magnitude(wavelengths, "m")
    ids = np.asarray(regions)
    start = _real(values=initial, name="initial")
    band = _real(values=wavelengths, name="wavelengths")
    if ids.shape != (len(mesh.cells),) or ids.dtype.kind not in "iu" or start.ndim != 1 or not start.size or np.any(ids < -1) or not np.array_equal(np.unique(ids[ids >= 0]), np.arange(len(start))):
        raise ValueError("Assign each design region to interior cells.")
    if band.ndim != 1 or not band.size or np.any(band <= 0) or np.any(np.asarray(bounds) <= 0):
        raise ValueError("Choose positive wavelengths and dielectric bounds.")
    active = np.flatnonzero(ids >= 0)
    base = np.broadcast_to(_numeric(values=background, name="background"), ids.shape).astype(complex)

    def evaluate(values):
        eps = base.copy()
        eps[active] = values[ids[active]]
        loss = 0.0
        gradient = np.zeros_like(values)
        device = MaxwellVolume(mesh=mesh, permittivity=eps, port_axis=axis)
        for wavelength in band:
            amplitude, partials = device.port_derivative(wavelength=wavelength, incident=incident, outgoing=outgoing, cells=active)
            loss += 1 - abs(amplitude) ** 2
            gradient += np.bincount(ids[active], weights=-2 * (amplitude.conjugate() * partials).real, minlength=len(start))
        return loss / len(band), gradient / len(band)

    return optimize_design(evaluate=evaluate, initial=start, bounds=bounds, offsets=offsets, iterations=iterations)
