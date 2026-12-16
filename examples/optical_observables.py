"""Measure the HE11 pair and estimate spectral derivatives at 1550 nm."""

import numpy as np
import OptiFEM as fem
from OptiFEM.geometries import StepIndexFiber

wavelength = 1550e-9  # m
core_radius = 4.1e-6  # m
aperture = 0.14  # fixed index-step NA
waist = 4.6e-6  # m
n2 = 2.6e-20  # illustrative uniform Kerr coefficient in m²/W
silica = fem.material_library["silica"]
fiber = StepIndexFiber(core_radius=core_radius, outer_radius=8 * core_radius, core=lambda wave: np.sqrt(silica(wavelength=wave) ** 2 + aperture**2), cladding=silica, resolution=4)
grid = wavelength + np.arange(-3, 4) * 10e-9
sweep = fiber.sweep(wavelengths=grid, target_index=1.4475, count=2, order=2, workers=1, assembly_workers=4)
modes = sweep[3]
print("Mode field diameter (µm)", modes.mode_field_diameter * 1e6)
print("Gaussian divergence NA", modes.numerical_aperture)
print("Core intensity fraction", modes.confinement_factor(region="core"))
print("Core power fraction", modes.power_fractions["core"])
print("Gaussian overlap", modes.gaussian_overlap(waist=waist))
print("Kerr coefficient (1/(W km))", modes.nonlinear_coefficient(n2=n2) * 1e3)

# Average the degenerate polarization pair before differentiating.
indices = np.array([branch.effective_indices.mean() for branch in sweep])
dispersion = fem.chromatic_dispersion(wavelengths=grid, effective_indices=indices)
slope = fem.dispersion_slope(wavelengths=grid, effective_indices=indices)
print("D at 1550 nm (ps/(nm km))", dispersion[3] * 1e6)
print("Slope at 1550 nm (ps/(nm² km))", slope[3] * 1e-3)
