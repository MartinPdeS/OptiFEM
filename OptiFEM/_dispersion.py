"""Spectral derivatives of tracked effective indices."""

import numpy as np
from numpy.typing import ArrayLike
from .core.arrays import _magnitude, _numeric, _real


def dispersion(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Estimate group velocity and group velocity dispersion of tracked branches.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least three increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W, M)
        Tracked effective indices. Only the real propagation phase is used.

    Returns
    -------
    velocity, beta2 : ndarray
        Group velocity in m/s and second frequency derivative in s²/m.
        Local polynomials use up to five samples. Endpoints are one-sided. Check wavelength-grid convergence.
    """
    grid = _real(values=_magnitude(wavelengths, "m"), name="wavelengths")
    indices = _numeric(values=_magnitude(effective_indices, "dimensionless"), name="effective_indices")
    if grid.ndim != 1 or grid.size < 3 or grid.min() <= 0 or np.any(np.diff(grid) <= 0) or indices.ndim not in (1, 2) or indices.shape[0] != len(grid):
        raise ValueError("Expected increasing positive wavelengths and matching modes")
    omega = 2 * np.pi * 299792458 / grid
    # Remove the exactly linear carrier before fitting beta. Differentiating
    # a first-difference array twice biases the first and last two samples.
    slope = np.empty_like(indices.real)
    curvature = np.empty_like(slope)
    count = min(5, len(grid))
    for i, frequency in enumerate(omega):
        start = min(max(i - count // 2, 0), len(grid) - count)
        local = slice(start, start + count)
        offset = omega[local] - frequency
        scale = abs(offset).max()
        weights = omega[local] if indices.ndim == 1 else omega[local, None]
        reduced = weights * (indices[local].real - indices[i].real)
        polynomial = np.linalg.solve(np.vander(offset / scale, N=count, increasing=True), reduced)
        slope[i] = (indices[i].real + polynomial[1] / scale) / 299792458
        curvature[i] = 2 * polynomial[2] / (scale**2 * 299792458)
    return 1 / slope, curvature


def group_index(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> np.ndarray:
    """Calculate dimensionless group indices from tracked propagation phases.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least three increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W, M)
        Tracked indices, with one column per branch.

    Returns
    -------
    ndarray
        Group indices of matching shape. Endpoint differences are one-sided.
    """
    velocity, _ = dispersion(wavelengths=wavelengths, effective_indices=effective_indices)
    return 299792458 / velocity


def _spectral_derivative(*, wavelengths: ArrayLike, effective_indices: ArrayLike, slope: bool) -> np.ndarray:
    """Differentiate the local real-index polynomial in scaled wavelength coordinates."""
    grid = _real(values=_magnitude(wavelengths, "m"), name="wavelengths")
    indices = _numeric(values=_magnitude(effective_indices, "dimensionless"), name="effective_indices").real
    minimum = 4 if slope else 3
    if grid.ndim != 1 or len(grid) < minimum or grid[0] <= 0 or np.any(np.diff(grid) <= 0) or indices.ndim not in (1, 2) or len(indices) != len(grid) or not indices.size:
        raise ValueError(f"Expected at least {minimum} increasing positive wavelengths and matching indices")
    count = min(5, len(grid))
    result = np.empty_like(indices)
    for i, wave in enumerate(grid):
        start = min(max(i - count // 2, 0), len(grid) - count)
        selection = slice(start, start + count)
        offsets = grid[selection] - wave
        scale = np.max(np.abs(offsets))
        # Centering the values removes the large constant phase index before
        # differentiating small changes on a potentially nonuniform grid.
        matrix = np.vander(offsets / scale, N=count, increasing=True)
        coefficients = np.linalg.solve(matrix, indices[selection] - indices[i])
        second = 2 * coefficients[2] / scale**2
        result[i] = -(second + wave * 6 * coefficients[3] / scale**3 if slope else wave * second) / 299792458
    return result


def chromatic_dispersion(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> np.ndarray:
    """Calculate D = −λ nʺ/c for tracked optical branches.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least three increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W,M)
        Tracked indices, with one column per branch. Uses the real part.

    Returns
    -------
    ndarray
        D in s/m² with the input index shape. Multiply by 1e6 for ps/(nm km).
        Uses up to five neighboring samples with one-sided endpoint stencils.
    """
    return _spectral_derivative(wavelengths=wavelengths, effective_indices=effective_indices, slope=False)


def dispersion_slope(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> np.ndarray:
    """Calculate the wavelength derivative of chromatic dispersion.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least four increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W,M)
        Tracked complex or real indices. Only the real part is differentiated.

    Returns
    -------
    ndarray
        Slope in s/m³ with the input index shape. Multiply by 1e-3 for
        ps/(nm² km). Check grid convergence because the third derivative
        amplifies numerical noise and mode tracking errors.
    """
    return _spectral_derivative(wavelengths=wavelengths, effective_indices=effective_indices, slope=True)
