"""
Refine a surface source
=======================

Prescribe a Gaussian boundary load, then let the discrete residual select tetrahedra for further refinement.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/adaptive_source.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import DiffusionSolver, Sample
from OptiFEM.plotting import grid_figure, mesh_figure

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

# %%
# Compare the same entrance face before and after the solve. Each child
# facet inherits the parent source density. Refine the original sampling
# separately if the Gaussian itself is poorly resolved.
figure, axes = plt.subplots(1, 2, figsize=(9, 5.2), sharex=True, sharey=True)
figure.subplots_adjust(left=0.09, right=0.97, bottom=0.14, top=0.9, wspace=0.12)
for ax, mesh in zip(axes, (space, result.space)):
    entrance = mesh.boundary_facets[mesh.face_indices(name="z_min")]
    ax.triplot(mesh.points[:, 0] * 1e3, mesh.points[:, 1] * 1e3, entrance, linewidth=0.42, color="#145872")
    ax.set(aspect="equal", xlabel="x (mm)", title=f"{len(entrance):,} entrance triangles")
axes[0].set_ylabel("y (mm)")
plt.show()

# %%
# Compare the peak fluence rate with the refined mesh below.
gallery_figure = mesh_figure(show_edges=False, space=result.space, values=result.field, label="Fluence rate (W/m²)")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# This is the final grid after residual-driven refinement.
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=result.space)
mesh_view
