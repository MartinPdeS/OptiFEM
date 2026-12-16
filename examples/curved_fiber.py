"""Measure the HE11 polarization pair with a fitted circular interface."""

import numpy as np
from OptiFEM.geometries import StepIndexFiber

wavelength = 1550e-9  # m
core_radius = 4.1e-6  # m
cladding_index = 1.444023621703261
numerical_aperture = 0.14
fiber = StepIndexFiber(core_radius=core_radius, outer_radius=8 * core_radius, core=np.hypot(cladding_index, numerical_aperture), cladding=cladding_index, resolution=5)
result = fiber.verify(wavelength=wavelength, target_index=1.4475, order=2, count=2, resolutions=[3, 4, 5], index_tolerance=1e-6)
print("Effective indices", result.modes.effective_indices)
print("Electric participation areas (µm²)", result.modes.effective_area * 1e12)
print(result.report())
