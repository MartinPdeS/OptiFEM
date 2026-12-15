"""Refine near a source, then adapt a diffusion solve using flux residuals."""

import numpy as np
from OptiFEM import DiffusionSolver, Sample

sample = Sample(size=(2e-3, 2e-3, 2e-3), origin=(-1e-3, -1e-3, 0))
sample.add_layer(name="Skin", thickness=0.4e-3)
sample.refine_interface(name="Skin", resolution=0.25e-3, distance=0.05e-3)
sample.refine_point(position=(0, 0, 0), radius=0.2e-3, resolution=0.08e-3, transition=0.3e-3)
space = sample.mesh(resolution=0.4e-3, workers=2, optimize=1)
print(space.quality_report())

absorption = np.array([20.0, 40.0])[space.cell_labels]  # 1/m
diffusion = 1 / (3 * (absorption + 1000.0))  # m
solver = DiffusionSolver(space=space, diffusion=diffusion, absorption=absorption, leakage=0.5)
top = space.face_indices(name="z_min")
centers = space.points[space.boundary_facets[top]].mean(axis=1)
source = np.zeros(len(space.boundary_facets))
source[top] = 500 * np.exp(-np.sum(centers[:, :2] ** 2, axis=1) / (0.25e-3) ** 2)  # W/m²

result = solver.solve_adaptive(boundary_source=source, tolerance=0.25, max_iterations=8)
for cells, estimate in zip(result.cell_counts, result.estimates):
    print(f"{cells} tetrahedra, relative indicator {estimate:.4g}")
print(f"Reached target = {result.converged}, peak fluence rate = {result.field.max():.4f} W/m²")
