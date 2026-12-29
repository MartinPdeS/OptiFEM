"""Transverse magnetic plane-wave expansion for periodic 3D dielectrics."""

from dataclasses import dataclass
import numpy as np
from .core.arrays import _magnitude


@dataclass(frozen=True)
class BlochBands3D:
    """Full-vector modes for a rectangular periodic cell.

    Attributes
    ----------
    frequency : ndarray
        Sorted frequencies in Hz, shape (K, B).
    wavevectors, periods : ndarray
        Reduced wavevectors (K, 3) and cell lengths in metres (3,).
    harmonics, magnetic : ndarray
        Integer reciprocal offsets (G, 3) and complex magnetic Fourier
        coefficients (K, B, G, 3) with unit RMS magnetic amplitude.
    residual : ndarray
        Eigenpair backward errors relative to operator Frobenius norm (K, B).
    permittivity : ndarray
        Piecewise constant relative permittivity in xyz order.
    """

    frequency: np.ndarray
    wavevectors: np.ndarray
    periods: np.ndarray
    harmonics: np.ndarray
    magnetic: np.ndarray
    residual: np.ndarray
    permittivity: np.ndarray

    def fields(self, *, index: int, band: int, positions=None):
        """Reconstruct complex E and H including the Bloch phase.

        Parameters
        ----------
        index, band : int
            Zero-based wavevector and mode indices.
        positions : array_like, optional
            Cartesian coordinates in metres (N, 3), including adjacent cells.
            Omit to evaluate all voxel centers by inverse FFT.

        Returns
        -------
        tuple
            Electric (V/m) and magnetic (A/m) arrays of shape (N, 3)
            or (*permittivity.shape, 3) on the voxel grid
            for exp(-i omega t). Static Gamma modes have no defined E.
        """
        positions = _magnitude(positions, "m")
        if not (0 <= index < len(self.frequency) and 0 <= band < self.frequency.shape[1]):
            raise ValueError("Choose a valid wavevector and band.")
        frequency = self.frequency[index, band]
        if frequency == 0:
            raise ValueError("Choose a nonzero frequency to reconstruct electric fields.")
        reduced = self.harmonics + self.wavevectors[index]
        magnetic = self.magnetic[index, band]
        displacement = -np.cross(reduced / self.periods, magnetic) / (frequency * 8.8541878128e-12)
        shape = np.array(self.permittivity.shape)
        coefficients = np.column_stack((displacement, magnetic))
        if positions is None:
            # Account for the half-voxel origin and add aliased harmonics on
            # axes sampled more coarsely than the reciprocal basis.
            spectrum = np.zeros((*shape, 6), complex)
            phase = np.exp(1j * np.pi * (reduced / shape).sum(axis=1))
            np.add.at(spectrum, tuple((self.harmonics % shape).T), coefficients * phase[:, None])
            values = np.fft.ifftn(spectrum, axes=(0, 1, 2), norm="forward")
            for axis, length in enumerate(shape):
                angle = 2j * np.pi * self.wavevectors[index, axis] * np.arange(length) / length
                np.moveaxis(values, axis, 0)[:] *= np.exp(angle)[:, None, None, None]
            return values[..., :3] / self.permittivity[..., None], values[..., 3:]
        sites = np.asarray(positions, float) / self.periods
        if sites.ndim != 2 or sites.shape[1] != 3 or not np.isfinite(sites).all():
            raise ValueError("Provide finite xyz positions in metres.")
        dielectric = self.permittivity[tuple((np.floor((sites % 1) * shape).astype(int) % shape).T)]
        values = np.empty((len(sites), 6), complex)
        for start in range(0, len(sites), 2048):
            block = slice(start, start + 2048)
            values[block] = np.exp(2j * np.pi * (sites[block] @ reduced.T)) @ coefficients
        return values[:, :3] / dielectric[:, None], values[:, 3:]


def solve_bloch_3d(*, periods, permittivity, wavevectors, bands: int = 6, cutoff: int = 1) -> BlochBands3D:
    """Solve curl(epsilon^-1 curl H) for a lossless nonmagnetic lattice.

    Parameters
    ----------
    periods : array_like
        Three positive orthogonal periods in metres.
    permittivity : array_like
        Real positive relative permittivity, scalar or (Nx, Ny, Nz) voxels
        starting at the origin. No dispersion or permeability contrast.
    wavevectors : array_like
        Reduced coordinates (K, 3) in reciprocal vectors 2 pi / period.
    bands : int
        Number of lowest frequencies, including two zero limits at Gamma.
    cutoff : int
        Maximum absolute harmonic per axis (1 to 3). The dense operator
        dimension is twice (2 cutoff + 1) cubed.

    Returns
    -------
    BlochBands3D
        Modes sorted independently at each k. A path gap alone cannot
        establish a complete gap over the Brillouin zone.
    """
    periods = _magnitude(periods, "m")
    wavevectors = _magnitude(wavevectors, "dimensionless")
    permittivity = _magnitude(permittivity, "dimensionless")
    if np.iscomplexobj(permittivity) or np.iscomplexobj(periods) or np.iscomplexobj(wavevectors):
        raise ValueError("Only real lattice data and lossless media are supported.")
    lengths = np.asarray(periods, float)
    vectors = np.asarray(wavevectors, float)
    medium = np.array(permittivity, float, copy=True, ndmin=3)
    if lengths.shape != (3,) or not np.all(np.isfinite(lengths) & (lengths > 0)):
        raise ValueError("Provide three finite positive lattice periods.")
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not len(vectors) or not np.all(abs(vectors) <= 0.5):
        raise ValueError("Supply reduced xyz wavevectors in the first Brillouin zone.")
    if medium.ndim != 3 or not medium.size or not np.all(np.isfinite(medium) & (medium > 0)):
        raise ValueError("Use finite positive dielectric voxels.")
    if type(cutoff) is not int or not 1 <= cutoff <= 3 or type(bands) is not int or not 1 <= bands <= 2 * (2 * cutoff + 1) ** 3:
        raise ValueError("Check plane-wave cutoff (1–3) and band count.")
    grid = np.arange(-cutoff, cutoff + 1)
    offsets = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    difference = offsets[:, None] - offsets[None, :]
    # Exact integral over each uniform voxel, including the half-cell phase.
    cycles = difference / medium.shape
    spectrum = np.fft.fftn(1 / medium) / medium.size
    inverse = spectrum[tuple(np.moveaxis(difference % medium.shape, -1, 0))]
    inverse *= np.prod(np.sinc(cycles), axis=-1) * np.exp(-1j * np.pi * cycles.sum(axis=-1))
    coupling = inverse.repeat(2, axis=0).repeat(2, axis=1)
    frequencies = np.empty((len(vectors), bands))
    residual = np.empty_like(frequencies)
    magnetic = np.empty((*frequencies.shape, len(offsets), 3), complex)
    for index, vector in enumerate(vectors):
        q = (offsets + vector) / lengths
        norm = np.linalg.norm(q, axis=1)
        direction = q / np.where(norm == 0, 1, norm)[:, None]
        direction[norm == 0] = [0, 0, 1]
        first = np.cross(direction, np.eye(3)[np.argmin(abs(direction), axis=1)])
        first /= np.linalg.norm(first, axis=1)[:, None]
        basis = np.stack((first, np.cross(direction, first)), axis=1)
        curls = np.cross(q[:, None], basis).reshape(-1, 3)
        operator = coupling * (curls @ curls.T)
        values, modes = np.linalg.eigh(operator)
        modes = modes[:, :bands]
        values = values[:bands]
        if not vector.any():
            values[:2] = 0
        frequencies[index] = 299792458 * np.sqrt(np.maximum(values, 0))
        residual[index] = np.linalg.norm(operator @ modes - modes * values, axis=0) / np.linalg.norm(operator)
        magnetic[index] = np.einsum("bgi,gij->bgj", modes.T.reshape(bands, -1, 2), basis)
    return BlochBands3D(frequencies, vectors.copy(), lengths.copy(), offsets, magnetic, residual, medium)
