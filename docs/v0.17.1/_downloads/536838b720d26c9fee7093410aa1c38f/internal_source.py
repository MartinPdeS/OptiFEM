"""
Find the peak of an internally illuminated slab
================================================

A uniform volume source generates light throughout a tetrahedral box.
The side walls reflect and both ends leak equally. Symmetry places the
maximum halfway through the slab. Increasing leakage lowers the field.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/internal_source.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import box_mesh, solve_diffusion
from OptiFEM.plotting import grid_figure, mesh_figure

thickness = 4e-3  # m
diffusion = 1 / 3060  # m
absorption = 20  # 1/m
generation = 1e4  # W/m³
space = box_mesh(size=(1e-3, 1e-3, thickness), shape=(3, 3, 13), order=2)
depth = space.points[:, 2]
ends = np.concatenate([space.face_indices(name=name) for name in ("z_min", "z_max")])
attenuation = np.sqrt(absorption / diffusion)
half = attenuation * thickness / 2
profiles = {}

# %%
# The analytical solution adds a symmetric hyperbolic cosine to the
# constant particular solution. Compare every node before plotting the
# transverse mean at each depth.
levels, layer = np.unique(depth, return_inverse=True)
for leakage in (0.0, 0.1, 0.5):
    boundary = np.zeros(len(space.boundary_facets))
    boundary[ends] = leakage
    field = solve_diffusion(space=space, diffusion=diffusion, absorption=absorption, leakage=boundary, volume_source=generation)
    denominator = diffusion * attenuation * np.sinh(half) + leakage * np.cosh(half)
    exact = generation / absorption * (1 - leakage * np.cosh(attenuation * (depth - thickness / 2)) / denominator)
    np.testing.assert_allclose(field, exact, rtol=5e-4)
    profiles[leakage] = np.bincount(layer, weights=field) / np.bincount(layer)

# %%
# When leakage vanishes, absorption balances generation everywhere.
figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
for leakage, values in profiles.items():
    axis.plot(levels * 1e3, values, "o-", markersize=3, label=f"Leakage = {leakage:g}")
axis.set(xlabel="Depth (mm)", ylabel="Fluence rate (W/m²)", title="Uniform internal generation", ylim=(0, 580))
axis.legend(ncol=3, loc="upper center")
axis.grid(alpha=0.2)
plt.show()

# %%
# The central maximum appears here for a leakage coefficient of 0.5.
gallery_figure = mesh_figure(show_edges=False, space=space, values=field, label="Fluence rate (W/m²)", colorscale="Magma", horizontal=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space, horizontal=True)
mesh_view
