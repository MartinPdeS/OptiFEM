"""
Scan a source across a slab
===========================

Reuse a single factorization to compare eight source positions at a fixed probe on the opposite face.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/source_scan.png'

import matplotlib.pyplot as plt
import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure, mesh_figure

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

# %%
# Keep the sampled peak irradiance fixed. The integrated load falls when
# the beam approaches an edge. Normalize each column first if the experiment
# holds injected power fixed instead.
figure, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
ax.plot(positions * 1e3, fluence[probe], "o-", color="#106e77", linewidth=2)
ax.axvline(space.points[probe, 0] * 1e3, color="#bb582d", linestyle="--", label="Probe x position")
ax.set(
    xlabel="Source position (mm)",
    ylabel="Probe fluence rate (W/m²)",
    title="Transmission through 3 mm of material",
)
ax.grid(alpha=0.2)
ax.legend()
plt.show()

# %%
# This view shows the fourth illumination position in the scan.
gallery_figure = mesh_figure(show_edges=False, space=space, values=fluence[:, 3], label="Fluence rate (W/m²)", colorscale="Magma")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space)
mesh_view
