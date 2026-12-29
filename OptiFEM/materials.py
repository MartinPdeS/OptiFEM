"""Optical materials evaluated at vacuum wavelengths in meters."""

from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from numpy.typing import ArrayLike
from .core.arrays import _magnitude, _numeric, _real


@dataclass(frozen=True, kw_only=True)
class Material:
    """Scalar complex index or wavelength-dependent optical material.

    Parameters
    ----------
    index : complex, callable or object
        Constant index, function of wavelength in m or PyOptik material
        exposing compute_refractive_index. Positive imaginary part denotes loss.
    """

    index: object

    def __post_init__(self):
        """Validate constant indices without evaluating dispersive models."""
        if not callable(self.index) and not hasattr(self.index, "compute_refractive_index"):
            value = _numeric(values=_magnitude(self.index, "dimensionless"), name="index")
            if value.ndim:
                raise ValueError("Expected a scalar refractive index")
            object.__setattr__(self, "index", value.item())

    def __call__(self, *, wavelength: float) -> complex:
        """Return the scalar complex index at a positive vacuum wavelength in m."""
        wavelength = _magnitude(wavelength, "m")
        wave = _real(values=wavelength, name="wavelength")
        if wave.ndim or wave <= 0:
            raise ValueError("Expected a positive scalar wavelength")
        if hasattr(self.index, "compute_refractive_index"):
            value = self.index.compute_refractive_index(wavelength=float(wave), out_of_range="raise")
            value = _magnitude(value, "dimensionless")
        elif callable(self.index):
            value = self.index(float(wave))
        else:
            value = self.index
        return complex(_numeric(values=_magnitude(value, "dimensionless"), name="index").item())

    @classmethod
    def sellmeier(cls, *, strengths: ArrayLike, resonances: ArrayLike, bounds: tuple[float, float]) -> "Material":
        """Construct a lossless Sellmeier model.

        Parameters
        ----------
        strengths : array_like, shape (N,)
            Dimensionless oscillator strengths.
        resonances : array_like, shape (N,)
            Resonance wavelengths in meters, unsquared.
        bounds : tuple of float
            Inclusive validity interval in meters.

        Returns
        -------
        Material
            Positive root of 1 + sum(B λ² / (λ² - λᵣ²)).
        """
        strengths = _magnitude(strengths, "dimensionless")
        resonances = _magnitude(resonances, "m")
        bounds = _magnitude(bounds, "m")
        coefficients = _real(values=strengths, name="strengths").copy()
        poles = _real(values=resonances, name="resonances").copy()
        limits = _real(values=bounds, name="bounds").copy()
        if coefficients.ndim != 1 or not coefficients.size or poles.shape != coefficients.shape or np.any(poles <= 0) or limits.shape != (2,) or not 0 < limits[0] < limits[1]:
            raise ValueError("Invalid Sellmeier coefficients or bounds")

        def evaluate(wavelength):
            """Return the real index within the stated validity range in meters."""
            if not limits[0] <= wavelength <= limits[1] or np.any(wavelength == poles):
                raise ValueError("Wavelength outside model bounds or at a pole")
            squared = 1 + np.sum(coefficients * wavelength**2 / (wavelength**2 - poles**2))
            if squared <= 0:
                raise ValueError("No positive real index at this wavelength")
            return np.sqrt(squared)

        return cls(index=evaluate)

    @classmethod
    def tabulated(cls, *, wavelengths: ArrayLike, indices: ArrayLike) -> "Material":
        """Interpolate complex refractive indices without extrapolation.

        Parameters
        ----------
        wavelengths : array_like, shape (N,)
            At least two strictly increasing wavelengths in meters.
        indices : array_like, shape (N,)
            Matching complex indices.

        Returns
        -------
        Material
            Piecewise linear index model.
        """
        wavelengths = _magnitude(wavelengths, "m")
        indices = _magnitude(indices, "dimensionless")
        grid = _real(values=wavelengths, name="wavelengths").copy()
        values = _numeric(values=indices, name="indices").copy()
        if grid.ndim != 1 or grid.size < 2 or values.shape != grid.shape or grid[0] <= 0 or np.any(np.diff(grid) <= 0):
            raise ValueError("Expected matching indices and increasing positive wavelengths")

        def evaluate(wavelength):
            """Interpolate inside the measured wavelength range in meters."""
            if not grid[0] <= wavelength <= grid[-1]:
                raise ValueError("Wavelength outside tabulated range")
            return np.interp(wavelength, grid, values)

        return cls(index=evaluate)


# Malitson fused silica and SCHOTT N-BK7. Source tables are linked in the guide.
material_library = MappingProxyType(
    {
        "vacuum": Material(index=1),
        "silica": Material.sellmeier(strengths=[0.6961663, 0.4079426, 0.8974794], resonances=np.array([0.0684043, 0.1162414, 9.896161]) * 1e-6, bounds=(210e-9, 6.7e-6)),
        "N-BK7": Material.sellmeier(strengths=[1.03961212, 0.231792344, 1.01046945], resonances=np.sqrt([0.00600069867, 0.0200179144, 103.560653]) * 1e-6, bounds=(300e-9, 2.5e-6)),
    }
)


@dataclass(frozen=True, kw_only=True)
class AnisotropicMaterial:
    """Full relative permittivity in the Cartesian waveguide frame.

    Parameters
    ----------
    permittivity : array_like or callable
        Complex (3,3) tensor or function of vacuum wavelength in meters.
    """

    permittivity: object

    def __call__(self, *, wavelength: float) -> np.ndarray:
        """Return the finite dimensionless (3,3) relative permittivity."""
        wavelength = _magnitude(wavelength, "m")
        wave = _real(values=wavelength, name="wavelength")
        if wave.ndim or wave <= 0:
            raise ValueError("Expected positive scalar wavelength")
        value = self.permittivity(float(wave)) if callable(self.permittivity) else self.permittivity
        tensor = _numeric(values=_magnitude(value, "dimensionless"), name="permittivity")
        if tensor.shape != (3, 3):
            raise ValueError("Expected a 3 by 3 tensor")
        return tensor

    @classmethod
    def uniaxial(cls, *, ordinary_index: complex, extraordinary_index: complex, optical_axis: ArrayLike):
        """Construct a uniaxial crystal from two indices and a nonzero real xyz direction."""
        axis = _real(values=optical_axis, name="axis")
        if axis.shape != (3,) or not np.linalg.norm(axis) > 0:
            raise ValueError("Expected a nonzero three-component optical axis")
        axis = axis / np.linalg.norm(axis)
        ordinary, extraordinary = _numeric(values=[ordinary_index, extraordinary_index], name="indices") ** 2
        return cls(permittivity=ordinary * np.eye(3) + (extraordinary - ordinary) * np.outer(axis, axis))


def thermal_transition(*, temperature, previous, time, midpoint, width, latent_heat, hot_ratio, relaxation_time, relaxed_ratio):
    """Evaluate cellwise phase change and conductivity relaxation in SI.

    The equilibrium liquid fraction follows a cubic smoothstep across
    midpoint ± width/2 (K). The extra volumetric heat capacity is the
    enthalpy secant for latent_heat (J/m³). The dimensionless conductivity
    multiplier combines liquid/solid conductivity contrast with independent
    exponential relaxation from unity toward relaxed_ratio over time (s).
    Relaxation time zero disables ageing. No hysteresis is assumed.
    """
    temperature = _magnitude(temperature, "K")
    previous = _magnitude(previous, "K")
    time = _magnitude(time, "s")
    midpoint = _magnitude(midpoint, "K")
    width = _magnitude(width, "K", difference=True)
    latent_heat = _magnitude(latent_heat, "J/m**3")
    hot_ratio = _magnitude(hot_ratio, "dimensionless")
    relaxation_time = _magnitude(relaxation_time, "s")
    relaxed_ratio = _magnitude(relaxed_ratio, "dimensionless")
    t, old, center, span, latent, ratio, tau, final = np.broadcast_arrays(*[_real(values=v, name="thermal property") for v in (temperature, previous, midpoint, width, latent_heat, hot_ratio, relaxation_time, relaxed_ratio)])
    if not 0 <= time < np.inf or np.any((t < 0) | (old < 0) | (center < 0) | (span <= 0) | (latent < 0) | (ratio <= 0) | (tau < 0) | (final <= 0) | ((tau == 0) & (final != 1))):
        raise ValueError("Check transition range, latent heat, conductivity ratios and relaxation time")
    a = np.clip((t - center) / span + 0.5, 0, 1)
    b = np.clip((old - center) / span + 0.5, 0, 1)
    phase = a**2 * (3 - 2 * a)
    # Factor the difference of the two cubics to avoid cancellation.
    slope = np.divide(a - b, t - old, out=np.array(1.0 / span), where=t != old)
    extra = latent * slope * np.maximum(0, 3 * (a + b) - 2 * (a * a + a * b + b * b))
    age = -np.expm1(-time / np.where(tau > 0, tau, 1))
    multiplier = ((1 - phase) + ratio * phase) * ((1 - age) + age * final)
    return phase, multiplier, extra
