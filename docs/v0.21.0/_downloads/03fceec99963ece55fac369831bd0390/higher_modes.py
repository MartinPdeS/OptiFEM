"""
Resolve the two orientations of LP11
=====================================

At 1064 nm this circular step-index fiber supports the fundamental
mode and two independent LP11 fields. The solver can rotate the pair
or reverse either sign. Compare their summed intensity across runs.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/higher_modes.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import fiber_mesh, solve_modes
from OptiFEM.plotting import grid_figure, mode_figure

radius = 4.1e-6  # m
wavelength = 1064e-9  # m
cladding = 1.444
core = np.hypot(cladding, 0.14)
space = fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=6, order=2)
radii = np.linalg.norm(space.points, axis=1)
inside = radii[space.cells[:, :3]].max(axis=1) <= radius * (1 + 1e-12)
indices, modes = solve_modes(space=space, wavelength=wavelength, refractive_index=np.where(inside, core, cladding), count=3)
assert np.all((indices > cladding) & (indices < core))
np.testing.assert_allclose(modes.T @ (space.mass() @ modes), np.eye(3), atol=1e-10)
print("Effective indices", indices)

# %%
# Sample both signed fields on the same grid. The final panel shows
# the sum of their squared amplitudes, normalized to its peak.
grid = np.linspace(-9, 9, 201) * 1e-6  # m
pair = np.array([space.sample_grid(values=field, x=grid, y=grid) for field in modes[:, 1:].T])
pair /= np.max(np.abs(pair))
intensity = np.sum(pair**2, axis=0)
figure, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained", sharey=True)
for axis, values, title in zip(axes, (*pair, intensity / intensity.max()), ("LP11 A", "LP11 B", "Summed intensity")):
    signed = axis != axes[-1]
    axis.imshow(
        values,
        origin="lower",
        extent=(-9, 9, -9, 9),
        cmap="RdBu_r" if signed else "inferno",
        vmin=-1 if signed else 0,
        vmax=1,
    )
    axis.add_patch(plt.Circle((0, 0), radius * 1e6, color="gray", fill=False, linestyle="--"))
    axis.set(title=title, xlabel="x (µm)")
axes[0].set_ylabel("y (µm)")
plt.show()

# %%
# The opposite signs of the first LP11 field identify the two lobes.
gallery_figure = mode_figure(space=space, field=modes[:, 1], radius=radius, signed=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=space)
mesh_view
