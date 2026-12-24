"""Resolve a silicon strip mode and compare the two vector element orders."""

import numpy as np
import OptiFEM as fem

wavelength = 1550e-9  # m
width = 500e-9  # m
height = 220e-9  # m
guide = fem.Waveguide(size=(3e-6, 2e-6), background="silica", resolution=32)
guide.add_rectangle(name="strip", width=width, height=height, material=3.48)
modes = guide.solve(wavelength=wavelength, target_index=2.45, order=2)
print("Effective index", modes.effective_indices[0])
print("Electric participation area (µm²)", modes.effective_area[0] * 1e12)

wavelengths = np.linspace(1530e-9, 1570e-9, 5)
branches = guide.sweep(wavelengths=wavelengths, target_index=2.45, order=2, workers=2)
indices = np.stack([result.effective_indices for result in branches])
print("Group index at 1550 nm with fixed silicon index", fem.group_index(wavelengths=wavelengths, effective_indices=indices)[2, 0])

study = guide.convergence_study(wavelength=wavelength, target_index=2.45, resolutions=[16, 24, 32])
print(study.summary())
