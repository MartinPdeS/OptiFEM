"""Coherent polarization response for the exp(-i omega t) convention."""

import numpy as np
from .core.arrays import _numeric, _real
from .scattering import solve_scattering_3d


def mueller_matrix(*, jones) -> np.ndarray:
    """Convert complex Jones matrices into real Stokes transformations.

    Parameters
    ----------
    jones : array_like, shape (..., 2, 2)
        Output components in rows and incoming components in columns.

    Returns
    -------
    ndarray
        Real matrices (..., 4, 4) acting on (I, Q, U, V), where
        V = 2 Im(conj(E1) E2). The units are squared amplitude units.
    """
    field = _numeric(values=jones, name="Jones matrix")
    if field.shape[-2:] != (2, 2):
        raise ValueError("Expected a final pair of Jones axes of length two")
    stokes = np.array([[[1, 0], [0, 1]], [[1, 0], [0, -1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]]])
    transformed = field[..., None, :, :] @ stokes @ field.conj().swapaxes(-1, -2)[..., None, :, :]
    return np.einsum("aij,...bji->...ab", stokes, transformed).real / 2


def scattering_polarimetry(*, mesh, wavelength, permittivity, pml_depth, **options) -> dict[str, object]:
    """Resolve both incident polarizations on a common observation grid.

    Parameters
    ----------
    mesh, wavelength, permittivity, pml_depth, **options
        As for solve_scattering_3d. The transverse projection of polarization
        sets the first input axis. The second is propagation cross first.
        Both circular illuminations are solved internally.

    Returns
    -------
    dict
        Unit directions (N,3), solid angle weights (N,), Jones amplitudes
        (N,2,2) in metres in the local polar and azimuthal basis, Mueller
        matrices (N,4,4) in m²/sr and two relative linear residuals.
    """
    if "ellipticity" in options:
        raise ValueError("Polarimetry solves both helicities")
    columns = []
    residuals = []
    for angle in (45, -45):
        result = solve_scattering_3d(mesh=mesh, wavelength=wavelength, permittivity=permittivity, pml_depth=pml_depth, ellipticity=angle, **options)
        azimuthal = np.cross(result.direction, result.directions)
        azimuthal /= np.linalg.norm(azimuthal, axis=1, keepdims=True)
        polar = np.cross(azimuthal, result.directions)
        columns.append(np.stack([np.sum(axis * result.amplitude, axis=1) for axis in (polar, azimuthal)], axis=-1))
        residuals.append(result.residual)
    jones = np.stack((columns[0] + columns[1], -1j * (columns[0] - columns[1])), axis=-1) / np.sqrt(2)
    return dict(directions=result.directions, weights=result.weights, jones=jones, mueller=mueller_matrix(jones=jones), residuals=tuple(residuals))


def retarder(*, retardance, angle) -> np.ndarray:
    """Evaluate an ideal lossless linear retarder.

    Parameters
    ----------
    retardance, angle : array_like
        Slow-axis phase delay and fast-axis rotation in radians. Arrays
        broadcast over wavelengths, fabrication scenarios and designs.

    Returns
    -------
    ndarray
        Jones matrices (...,2,2) with common fast-axis phase removed.
    """
    phase = _real(values=retardance, name="retardance")
    orientation = _real(values=angle, name="angle")
    slow = np.stack((-np.sin(orientation), np.cos(orientation)), axis=-1)
    return np.eye(2) + np.expm1(1j * phase)[..., None, None] * slow[..., None, :] * slow[..., :, None]
