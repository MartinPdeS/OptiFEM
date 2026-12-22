"""Reduced educational models with explicit physical assumptions, independent of FEM."""

import numpy as np


def response(*, study: str, x, y, wavelength=1.55e-6) -> np.ndarray:
    """Evaluate an idealized device response on broadcast parameter arrays.

    Parameters
    ----------
    study : str
        Device name. See the branch descriptions below for the assumptions.
    x, y : array_like
        SI units. Inputs by study are path difference and wavelength (mzi),
        temperature rise and length (switch), wavelength and loaded Q (cavity),
        distance and inverse pitch parameter (grin), distance and flow speed
        (mixer), intensity and radius (particle), frequency and loss ratio
        (absorber), radius and index contrast (bend), voltage and initial gap
        (mems), or length and supermode index splitting (coupler).

    wavelength : float
        Vacuum wavelength in metres for the switch and coupler models.

    Returns
    -------
    ndarray
        Power fraction for mzi, switch, cavity, absorber and coupler.
        Otherwise ray height in m, mixing index, surface temperature rise in K,
        turning-point clearance in m or stable displacement in m, respectively.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(y <= 0) or np.any(x < 0):
        raise ValueError("Use finite nonnegative first inputs and positive second inputs")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Use a positive finite wavelength")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        if study == "mzi":
            # Balanced 50:50 splitters and a specified optical path difference.
            return np.cos(np.pi * x / y) ** 2
        if study == "switch":
            # Uniform thermo-optic phase shift in one arm.
            return np.sin(np.pi * 1.86e-4 * x * y / wavelength) ** 2
        if study == "cavity":
            if np.any(x == 0):
                raise ValueError("Wavelength must be positive")
            return 1 / (1 + (2 * y * (1.55e-6 / x - 1)) ** 2)
        if study == "grin":
            # Paraxial ray launched parallel to the axis at 50 µm.
            return 50e-6 * np.cos(x * y)
        if study == "mixer":
            # First transverse cosine harmonic under plug flow, no axial diffusion.
            return -np.expm1(-1e-9 * (np.pi / 100e-6) ** 2 * x / y)
        if study == "particle":
            # Absorption cross section πr², infinite medium with k=0.6 W/(m K).
            return x * y / (4 * 0.6)
        if study == "absorber":
            # Single port temporal coupled-mode theory, external Q=20.
            return 4 * y / ((1 + y) ** 2 + (40 * (x / 2e14 - 1)) ** 2)
        if study == "bend":
            # Outside the core n_clad(1+r/R) = n_eff at the turning point.
            return x * y / 1.444 - 4e-6
        if study == "mems":
            # Parallel plates, area 100 µm × 100 µm and spring constant 1 N/m.
            drive = 8.8541878128e-12 * 1e-8 * x**2 / (2 * y**3)
            if np.any(drive >= 4 / 27):
                raise ValueError("Pull-in reached. Reduce the bias or increase the gap.")
            low, high = np.zeros_like(x), np.full_like(x, 1 / 3)
            for _ in range(55):
                middle = (low + high) / 2
                below = middle * (1 - middle) ** 2 < drive
                low = np.where(below, middle, low)
                high = np.where(below, high, middle)
            return low * y
        if study == "coupler":
            return np.sin(np.pi * x * y / wavelength) ** 2
    raise ValueError("Unknown device study")
