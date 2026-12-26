"""
Refine one absorbing inclusion
===============================

A local target spacing changes the mesh around one inclusion. Compare the
triangles on the entrance face and inspect the quality of the full volume.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/local_mesh.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import Sample
from OptiFEM.plotting import grid_figure

sample = Sample(size=(6e-3, 4e-3, 2e-3), origin=(-3e-3, -2e-3, 0))
sample.add_layer(name="Skin", thickness=0.5e-3)
center = np.array([-0.8, 0, 0.6]) * 1e-3  # m
radius = 0.55e-3  # m
sample.add_sphere(name="Absorber", center=center, radius=radius)
sample.refine_region(name="Absorber", resolution=0.08e-3, transition=0.6e-3)
space = sample.mesh(resolution=0.5e-3, workers=2, optimize=1)
absorber = space.cell_labels == space.region_names.index("Absorber")
relative_error = abs(space.measures[absorber].sum() / (4 * np.pi * radius**3 / 3) - 1)
print(f"Absorber volume error = {relative_error:.2%}")
print(space.quality_report())
assert relative_error < 0.02

# %%
# The color shows the local facet area. The dashed circle is the projection
# of the buried absorber, whose nearest point lies 50 µm below this face.
top = space.face_indices(name="z_min")
faces = space.boundary_facets[top]
x, y = space.points[:, :2].T * 1e3  # mm
figure, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
mesh = ax.tripcolor(
    x,
    y,
    faces,
    facecolors=space.boundary_measures[top] * 1e6,
    cmap="viridis_r",
    edgecolors="#18364c",
    linewidth=0.45,
)
ax.add_patch(plt.Circle(center[:2] * 1e3, radius * 1e3, linestyle="--", edgecolor="white", linewidth=1.6, fill=False))
ax.set(aspect="equal", xlabel="x (mm)", ylabel="y (mm)", title="Local refinement above a spherical absorber")
figure.colorbar(mesh, ax=ax, label="Entrance triangle area (mm²)")
plt.show()

# %%
# Rotate the exterior to inspect the refined triangles near the inclusion.
# Choose Cutaway to expose the faces of the interior tetrahedra.
gallery_figure = grid_figure(space=space)
gallery_figure
