"""
Measure phase lag in a modulated slab
=====================================

A uniform source illuminates the front of a slab. The side walls reflect
light and both ends leak. With the positive exponential time convention,
a negative phase means that the signal lags behind the source.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/harmonic_diffusion.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import box_mesh, solve_diffusion
from OptiFEM.plotting import grid_figure, mesh_figure

size = (2e-3, 2e-3, 4e-3)  # m
diffusion = 1 / 3060  # m
absorption = 20  # 1/m
speed = 299792458 / 1.4  # m/s
incident_load = 500  # W/m²
end_leakage = 0.5
space = box_mesh(size=size, shape=(4, 4, 9), order=2)
source = np.zeros(len(space.boundary_facets))
source[space.face_indices(name="z_min")] = incident_load
leakage = np.zeros_like(source)
for face in ("z_min", "z_max"):
    leakage[space.face_indices(name=face)] = end_leakage

# %%
# Integrate the boundary load against each basis function. Only the
# volume reaction changes with modulation frequency.
rhs = space.boundary_mass(coefficient=source) @ np.ones(len(space.points))
fixed = space.stiffness(coefficient=diffusion) + space.boundary_mass(coefficient=leakage)
depth = space.points[:, 2]
fields = {}
for frequency in (0, 250, 750):  # MHz
    reaction = absorption + 2j * np.pi * frequency * 1e6 / speed
    system = fixed + space.mass(coefficient=reaction)
    field = system.solve(rhs=rhs)
    fields[frequency] = field
    attenuation = np.sqrt(reaction / diffusion)
    ratio = end_leakage / (diffusion * attenuation)
    length = attenuation * size[2]
    remaining = attenuation * (size[2] - depth)
    exact = incident_load * (np.cosh(remaining) + ratio * np.sinh(remaining)) / (diffusion * attenuation * ((1 + ratio**2) * np.sinh(length) + 2 * ratio * np.cosh(length)))
    error = np.linalg.norm(field - exact) / np.linalg.norm(exact)
    print(f"{frequency} MHz, relative nodal error {error:.3e}")
    assert error < 1e-3

steady = solve_diffusion(space=space, diffusion=diffusion, absorption=absorption, leakage=leakage, boundary_source=source)
np.testing.assert_allclose(fields[0], steady, rtol=1e-10)

# %%
# Sample the centre line in increasing depth order.
line = np.flatnonzero(np.all(np.isclose(space.points[:, :2], np.array(size[:2]) / 2), axis=1))
line = line[np.argsort(depth[line])]
figure, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
for frequency, values in fields.items():
    axes[0].plot(depth[line] * 1e3, np.abs(values[line]), "o-", label=f"{frequency} MHz", markersize=3)
    axes[1].plot(depth[line] * 1e3, np.angle(values[line], deg=True), "o-", markersize=3)
axes[0].set_ylabel("Fluence rate amplitude (W/m²)")
axes[1].set_ylabel("Phase (degrees)")
axes[0].legend()
for axis in axes:
    axis.set_xlabel("Depth (mm)")
    axis.grid(alpha=0.2)
plt.show()

# %%
# Inspect the phase in degrees at 750 MHz. Depth runs from left to right.
gallery_figure = mesh_figure(show_edges=False, space=space, values=np.angle(fields[750], deg=True), label="Phase (°)", colorscale="Plasma", horizontal=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space, horizontal=True)
mesh_view
