"""
Verify diffusion against a slab solution
========================================

Check the integrated Robin equation and compare the center line against an independent one-dimensional solution.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/slab_balance.png'

import matplotlib.pyplot as plt
import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure, mesh_figure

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

# %%
# Reflecting side walls and uniform illumination make the exact field a
# function of depth alone. Both end faces have leakage coefficient 0.5.
depth = np.linspace(0, size[2], 250)
attenuation = np.sqrt(absorption / diffusion)
ratio = 0.5 / (diffusion * attenuation)
remaining = attenuation * (size[2] - depth)
denominator = diffusion * attenuation * ((1 + ratio**2) * np.sinh(attenuation * size[2]) + 2 * ratio * np.cosh(attenuation * size[2]))
reference = illumination.max() * (np.cosh(remaining) + ratio * np.sinh(remaining)) / denominator
center = np.all(np.isclose(space.points[:, :2], size[:2] / 2), axis=1)
assert abs(balance) < 1e-10 * power
np.testing.assert_allclose(fluence[center], np.interp(space.points[center, 2], depth, reference), rtol=0.005)

figure, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
ax.plot(depth * 1e3, reference, color="#155b75", linewidth=2.5, label="Analytical")
ax.plot(
    space.points[center, 2] * 1e3,
    fluence[center],
    "o",
    color="#be5229",
    markersize=4,
    label="Finite elements",
)
ax.set(xlabel="Depth (mm)", ylabel="Fluence rate (W/m²)", title="Uniform illumination at z = 0")
ax.legend()
ax.grid(alpha=0.2)
plt.show()

# %%
# Rotate the slab to check the uniformity of each end face.
gallery_figure = mesh_figure(show_edges=False, space=space, values=fluence, label="Fluence rate (W/m²)", horizontal=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space, horizontal=True)
mesh_view
