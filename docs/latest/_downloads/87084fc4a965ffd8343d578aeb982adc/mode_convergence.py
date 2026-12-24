"""
Measure mode convergence
========================

Track the LP01 effective index and the residual indicator separately as the triangle count increases.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/mode_convergence.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import fiber_mesh, solve_mode_adaptive
from OptiFEM.plotting import grid_figure, mode_figure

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

# %%
# This independent scalar reference is the LP01 root of the step-index
# characteristic equation for the material and wavelength above. Recompute
# it if the physical inputs change.
reference_index = 1.447490504877299
error = np.abs(np.asarray(result.effective_indices) - reference_index)
assert error[-1] < error[0]
figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.9), layout="constrained")
for ax, values, label, color in zip(
    axes,
    (error, result.estimates),
    ("Absolute index error", "Relative residual indicator"),
    ("#bb582d", "#106e77"),
):
    ax.semilogy(result.cell_counts, values, "o-", color=color)
    ax.set(xlabel="Triangles", title=label)
    ax.grid(alpha=0.2)
    ax.ticklabel_format(axis="x", style="plain")
plt.show()

# %%
# Inspect the normalized intensity on the final adaptive grid.
gallery_figure = mode_figure(space=result.space, field=result.field, radius=radius)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The final adaptive mesh resolves the fiber core.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=result.space)
mesh_view
