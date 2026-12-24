"""
Compare linear and quadratic tetrahedra
========================================

Use the same slab and illumination for both spatial orders. The lateral
walls reflect light and the end faces have Robin leakage. Uniform input
makes the exact field a function of depth alone. Here, order refers to
the polynomial used for the spatial field.

The shape specifies the corner grid. Order two adds one shared node at
each edge midpoint, including the diagonals inside each voxel.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/quadratic_tetrahedra.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import box_mesh, solve_diffusion
from OptiFEM.plotting import grid_figure, mesh_figure

size = (2e-3, 2e-3, 4e-3)  # m
diffusion = 1 / 3060  # m
absorption = 20  # 1/m
end_leakage = 0.5
incident_load = 500  # Robin right-hand side in W/m²
attenuation = np.sqrt(absorption / diffusion)
ratio = end_leakage / (diffusion * attenuation)
optical_depth = attenuation * size[2]
denominator = diffusion * attenuation * ((1 + ratio**2) * np.sinh(optical_depth) + 2 * ratio * np.cosh(optical_depth))

# %%
# Compare nodal values to the analytical solution on each mesh. This
# discrete relative norm includes the edge nodes of quadratic meshes.
counts = [3, 5, 7]
nodes = np.empty((2, len(counts)), dtype=int)
errors = np.empty_like(nodes, dtype=float)
for row, order in enumerate((1, 2)):
    for column, count in enumerate(counts):
        space = box_mesh(size=size, shape=(count, count, 2 * count - 1), order=order)
        source = np.zeros(len(space.boundary_facets))
        leakage = np.zeros_like(source)
        source[space.face_indices(name="z_min")] = incident_load
        for face in ("z_min", "z_max"):
            leakage[space.face_indices(name=face)] = end_leakage
        field = solve_diffusion(
            space=space,
            diffusion=diffusion,
            absorption=absorption,
            leakage=leakage,
            boundary_source=source,
        )
        remaining = attenuation * (size[2] - space.points[:, 2])
        exact = incident_load * (np.cosh(remaining) + ratio * np.sinh(remaining)) / denominator
        nodes[row, column] = len(field)
        errors[row, column] = np.linalg.norm(field - exact) / np.linalg.norm(exact)
        print(f"Order {order}, {len(field):,} nodes, relative error {errors[row, column]:.3e}")

# %%
# The 225-node cases sample the same coordinates. They use different
# tetrahedral connectivity and different basis functions.
assert nodes[0, 1] == nodes[1, 0] == 225
assert errors[1, 0] < errors[0, 1]
figure, ax = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
for row, name, color in [(0, "Linear", "#116878"), (1, "Quadratic", "#b45124")]:
    ax.loglog(nodes[row], errors[row], "o-", color=color, label=name, linewidth=2)
ax.axvline(225, linestyle=":", color="#626b74")
ax.set(xlabel="Number of nodes", ylabel="Relative nodal error", title="Spatial accuracy in a 4 mm slab")
ax.grid(alpha=0.2, which="both")
ax.legend()
plt.show()

# %%
# On this smooth slab, changing order reduces error at the shared node
# count. Ten-node elements also have larger local matrices. Equal node
# counts do not imply equal assembly costs, memory use or solve times.

# %%
# Inspect the final quadratic mesh and its fluence rate. Shading uses the edge nodes as well as the vertices.
gallery_figure = mesh_figure(show_edges=False, space=space, values=field, label="Fluence rate (W/m²)", horizontal=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# This is the finest quadratic mesh in the comparison.
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space, horizontal=True)
mesh_view
