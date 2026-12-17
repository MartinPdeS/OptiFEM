"""
Refine a corner in three dimensions
===================================

Resolve a small source in the lower corner without extending each new
grid plane across the full slab.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/octree_corner.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import mesh_figure

length = 4e-3  # m
tree = fem.Octree(size=(length,) * 3)
for depth in range(4):
    tree.refine(marked=np.all(tree.centers <= length / 2 ** (depth + 1), axis=1))
space = tree.mesh()
print(f"{len(tree.centers)} leaves, {len(space.cells)} tetrahedra")
print(f"Smallest leaf width = {tree.widths.min() * 1e6:.0f} µm")
np.testing.assert_allclose(space.measures.sum(), length**3, atol=0)
np.testing.assert_allclose(space.boundary_measures.sum(), 6 * length**2, atol=0)

# %%
# Inspect the transition triangles. The small faces should meet the
# coarse faces without leaving exposed internal boundaries.
gallery_figure = mesh_figure(space=space)
gallery_figure.update_layout(scene_camera_eye=dict(x=-1.45, y=-1.65, z=-1.25))
gallery_figure
