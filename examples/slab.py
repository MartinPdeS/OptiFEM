"""Illuminate a 2 mm × 2 mm slab with reflecting sides and Robin end faces."""

import numpy as np
import OptiFEM as fem

size = np.array([2, 2, 4]) * 1e-3  # m
absorption = 20.0  # 1/m
reduced_scattering = 1000.0  # 1/m
diffusion = 1 / (3 * (absorption + reduced_scattering))  # m
power = 1e-3  # W
space = fem.box_mesh(size=size, shape=(9, 9, 33))
depths = space.points[space.boundary_facets, 2]
top = np.all(depths == 0, axis=1)
bottom = np.all(depths == size[2], axis=1)
leakage = 0.5 * (top | bottom)
illumination = 2 * power / (size[0] * size[1]) * top

fluence = fem.solve_diffusion(
    space=space,
    diffusion=diffusion,
    absorption=absorption,
    leakage=leakage,
    boundary_source=illumination,
)
absorbed = (space.mass(coefficient=absorption) @ fluence).sum()
outgoing_current = (space.boundary_mass(coefficient=leakage) @ fluence).sum()
balance = absorbed + outgoing_current - 2 * power
print(f"Mean top fluence rate = {fluence[space.points[:, 2] == 0].mean():.4f} W/m²")
print(f"Mean bottom fluence rate = {fluence[space.points[:, 2] == size[2]].mean():.4f} W/m²")
print(f"Integrated Robin equation residual = {balance:.3e} W")
