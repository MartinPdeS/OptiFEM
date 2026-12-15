"""Compute a weak-guidance LP01 mode at 1550 nm with a finite cladding."""

import numpy as np
import OptiFEM as fem

wavelength = 1550e-9  # m
core_radius = 4.1e-6  # m
cladding_index = 1.444023621703261
numerical_aperture = 0.14
core_index = np.hypot(cladding_index, numerical_aperture)
space = fem.fiber_mesh(core_radius=core_radius, outer_radius=8 * core_radius, resolution=8, order=2)
radius = np.linalg.norm(space.points, axis=1)
core = radius[space.cells[:, :3]].max(axis=1) <= core_radius * (1 + 1e-12)

indices, fields = fem.solve_modes(
    space=space,
    wavelength=wavelength,
    refractive_index=np.where(core, core_index, cladding_index),
)
print(f"LP01 effective index = {indices[0]:.9f}")
print(f"Propagation constant = {2 * np.pi * indices[0] / wavelength:.3e} rad/m")
