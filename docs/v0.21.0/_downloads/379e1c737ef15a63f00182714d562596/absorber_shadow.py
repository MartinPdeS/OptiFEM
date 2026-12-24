"""
Image the shadow of a buried absorber
======================================

Illuminate an entire face and compare the opposite face with and without
a spherical inclusion. Use the same mesh and diffusion coefficient for
both solves to isolate the effect of added absorption.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/absorber_shadow.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import Sample, solve_diffusion
from OptiFEM.plotting import grid_figure, mesh_figure

sample = Sample(size=(6e-3, 4e-3, 3e-3), origin=(-3e-3, -2e-3, 0))
center = np.array([-0.8, 0.4, 2.0]) * 1e-3  # m
radius = 0.55e-3  # m
sample.add_sphere(name="Target", center=center, radius=radius)
sample.refine_region(name="Target", resolution=0.14e-3, transition=0.4e-3)
space = sample.mesh(resolution=0.28e-3)
target = space.cell_labels == space.region_names.index("Target")
source = np.zeros(len(space.boundary_facets))
source[space.face_indices(name="z_min")] = 500  # W/m²
leakage = np.zeros_like(source)
for face in ("z_min", "z_max"):
    leakage[space.face_indices(name=face)] = 0.5

# %%
# Compute the percentage drop in fluence rate at each exit node.
fields = []
for extra in (0, 300):  # 1/m
    fields.append(
        solve_diffusion(
            space=space,
            diffusion=1 / 3060,
            absorption=20 + extra * target,
            leakage=leakage,
            boundary_source=source,
        )
    )
faces = space.boundary_facets[space.face_indices(name="z_max")]
nodes, triangles = np.unique(faces.ravel(), return_inverse=True)
contrast = 100 * (1 - fields[1][nodes] / fields[0][nodes])
peak = space.points[nodes[contrast.argmax()], :2]
assert np.linalg.norm(peak - center[:2]) < radius
print(f"Peak contrast {contrast.max():.1f}%")

# %%
# The dashed outline projects the sphere onto the exit plane.
figure, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
x, y = space.points[nodes, :2].T * 1e3  # mm
image = axis.tripcolor(x, y, triangles.reshape(-1, 3), contrast, shading="gouraud", cmap="inferno", vmin=0)
axis.add_patch(plt.Circle(center[:2] * 1e3, radius * 1e3, linestyle="--", color="white", fill=False))
axis.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)", title="Transmission loss on the exit face")
figure.colorbar(image, ax=axis, label="Fluence rate reduction (%)")
plt.show()

# %%
# Rotate the sample to see how the relative fluence reduction varies over the entire boundary.
reduction = 100 * (1 - fields[1] / fields[0])
gallery_figure = mesh_figure(space=space, values=reduction, label="Reduction (%)", show_edges=False)
# Start on the exit face and scale the colors to the visible surface.
gallery_figure.update_scenes(camera_eye=dict(x=0.55, y=-1.05, z=2.1))
gallery_figure.update_traces(cmin=0, cmax=reduction[space.boundary_facets].max())
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space)
mesh_view
