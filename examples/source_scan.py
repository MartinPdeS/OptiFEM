"""Scan eight illumination spots with a single sparse factorization."""

import numpy as np
import OptiFEM as fem

size = np.array([8, 4, 3]) * 1e-3  # m
space = fem.box_mesh(size=size, shape=(17, 9, 9))
centers = space.points[space.boundary_facets].mean(axis=1)
positions = np.linspace(0.5, 7.5, 8) * 1e-3  # m
distance_squared = (centers[:, 0, None] - positions) ** 2 + (centers[:, 1, None] - size[1] / 2) ** 2
illumination = (centers[:, 2, None] == 0) * 500 * np.exp(-distance_squared / (0.5e-3) ** 2)  # W/m²

solver = fem.DiffusionSolver(space=space, diffusion=1 / 3060, absorption=20, leakage=0.5)
fluence = solver.solve(boundary_source=illumination)
probe = np.argmin(np.linalg.norm(space.points - [2e-3, 2e-3, 3e-3], axis=1))
for position, value in zip(positions, fluence[probe]):
    print(f"Source x = {position * 1e3:.1f} mm, probe fluence rate = {value:.5g} W/m²")
