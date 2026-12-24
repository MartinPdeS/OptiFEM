"""Check complex transmission through an empty 500 nm TEM fixture."""

import numpy as np
import OptiFEM as fem

size = (200e-9, 180e-9, 500e-9)  # m
wavelengths = np.array([1.5e-6, 1.6e-6])  # m
study = fem.verify_ports(size=size, wavelengths=wavelengths, shapes=[(3, 3, 6), (4, 4, 9), (5, 5, 12), (6, 6, 14)], tolerance=0.03)
for level in study["history"]:
    print(level)
for wave, result in zip(wavelengths, study["results"]):
    exact = np.exp(2j * np.pi * size[2] / wave)
    print(wave * 1e9, "nm, complex transmission error", abs(result.s21 - exact))
assert study["passed"]
