"""
Map a guided fiber mode
=======================

Separate a guided mode from a finite-box solution and evaluate its intensity on a regular grid.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/fiber_mode.png'

import matplotlib.pyplot as plt
import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure, mode_figure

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

# %%
# Field columns are normalized by the mass matrix. Divide the squared
# amplitude by its peak for the display. The dashed circle marks the core.
axis = np.linspace(-12, 12, 301) * 1e-6
amplitude = space.sample_grid(values=fields[:, 0], x=axis, y=axis)
intensity = amplitude**2 / np.nanmax(amplitude**2)
assert cladding_index < indices[0] < core_index

figure, ax = plt.subplots(figsize=(7, 4.6), layout="constrained")
image = ax.imshow(intensity, origin="lower", extent=(-12, 12, -12, 12), cmap="inferno", vmin=0, vmax=1)
ax.add_patch(plt.Circle((0, 0), core_radius * 1e6, color="white", fill=False, linestyle="--", linewidth=1.3))
ax.set(xlabel="x (µm)", ylabel="y (µm)", title=f"Fundamental mode at 1550 nm   ·   n_eff = {indices[0]:.7f}")
figure.colorbar(image, ax=ax, label="Peak-normalized intensity")
plt.show()

# %%
# Zoom into the normalized intensity and hover to read the field coordinates.
gallery_figure = mode_figure(space=space, field=fields[:, 0], radius=core_radius)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=space)
mesh_view
