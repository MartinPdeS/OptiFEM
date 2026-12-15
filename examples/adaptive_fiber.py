"""Adapt linear triangles for a step-index fiber at 1550 nm."""

import numpy as np
from OptiFEM import fiber_mesh, solve_mode_adaptive

radius = 4.1e-6  # m
wavelength = 1550e-9  # m
cladding_index = 1.444023621703261
core_index = np.hypot(cladding_index, 0.14)
mesh = fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=4)
radii = np.linalg.norm(mesh.points, axis=1)
core = radii[mesh.cells].max(axis=1) <= radius * (1 + 1e-12)
index = np.where(core, core_index, cladding_index)

result = solve_mode_adaptive(space=mesh, wavelength=wavelength, refractive_index=index, tolerance=0.4, max_iterations=6)
for cells, estimate, effective_index in zip(result.cell_counts, result.estimates, result.effective_indices):
    print(f"{cells} triangles, relative indicator {estimate:.4g}, LP01 effective index {effective_index:.9f}")
print(f"Reached target = {result.converged}")
