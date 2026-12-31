"""
Locate a change in scattering
==============================

A uniform input and reflecting side walls give a depth-only profile.
The interface coincides with a plane of the tetrahedral mesh. A lower
diffusion coefficient in the second layer steepens the fluence gradient
while the normal current stays continuous.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/layered_slab.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import box_mesh, solve_diffusion
from OptiFEM.plotting import grid_figure, mesh_figure

size = (1e-3, 1e-3, 4e-3)  # m
interface = 2e-3  # m
absorption = 20  # 1/m
space = box_mesh(size=size, shape=(3, 3, 25), order=2)
depth = space.points[:, 2]
centers = depth[space.cells].mean(axis=1)
source = np.zeros(len(space.boundary_facets))
source[space.face_indices(name="z_min")] = 500  # W/m²
leakage = np.zeros_like(source)
for face in ("z_min", "z_max"):
    leakage[space.face_indices(name=face)] = 0.5

# %%
# Check the balance between the incident load, volume absorption and
# leakage through the two ends before taking a central line through the box.
line = np.flatnonzero(np.all(np.isclose(space.points[:, :2], np.array(size[:2]) / 2), axis=1))
line = line[np.argsort(depth[line])]
profiles = {}
for scattering in (1000, 3000):  # reduced scattering in 1/m
    diffusion = 1 / (3 * (absorption + np.where(centers < interface, 1000, scattering)))
    field = solve_diffusion(space=space, diffusion=diffusion, absorption=absorption, leakage=leakage, boundary_source=source)
    absorbed = (space.mass(coefficient=absorption) @ field).sum()
    lost = (space.boundary_mass(coefficient=leakage) @ field).sum()
    np.testing.assert_allclose(absorbed + lost, source @ space.boundary_measures, rtol=1e-10)
    profiles[scattering] = field[line]

# %%
# Compare the two slabs under the same boundary load.
figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
axis.axvspan(2, 4, color="#e2eff5")
for scattering, values in profiles.items():
    axis.plot(depth[line] * 1e3, values, linewidth=2, label=f"Second layer {scattering} m⁻¹")
axis.set(xlabel="Depth (mm)", ylabel="Fluence rate (W/m²)", title="Reduced scattering beyond 2 mm")
axis.legend()
axis.grid(alpha=0.2)
plt.show()

# %%
# Inspect the field for the more strongly scattering second layer.
gallery_figure = mesh_figure(show_edges=False, space=space, values=field, label="Fluence rate (W/m²)", horizontal=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space, horizontal=True)
mesh_view
