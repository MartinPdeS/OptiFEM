"""
Inspect coupled silicon rails
=============================

Switch between the two supermodes and view the signed transverse
field. Estimate the first complete transfer length for identical rails.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/coupler_modes.png'

import OptiFEM as fem
from OptiFEM.plotting import grid_figure

guide = fem.geometries.DirectionalCoupler(width=0.5e-6, height=0.22e-6, gap=0.2e-6, core=3.48, background=1.44, size=(2.8e-6, 1.62e-6), resolution=48)
modes = guide.solve(wavelength=1550e-9, target_index=2.5, count=2, order=2)
print("Effective indices", modes.effective_indices)
print("Transfer length (µm)", modes.coupling_length * 1e6)
gallery_figure = modes.plot(component="Ex", part="real")
# Outline both 500 × 220 nm silicon cores in the transverse plane.
for side in [-1, 1]:
    gallery_figure.add_scatter3d(x=[side * value for value in (0.1, 0.6, 0.6, 0.1, 0.1)], y=[-0.11, -0.11, 0.11, 0.11, -0.11], z=[0.001] * 5, mode="lines", line=dict(width=3, color="#e9a324"), hoverinfo="skip")
gallery_figure.update_layout(scene=dict(xaxis_range=[-1.0, 1.0], yaxis_range=[-0.55, 0.55], zaxis_range=[-0.1, 0.1], aspectratio=dict(x=2.2, y=1.21, z=0.01)))
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=modes.space)
mesh_view
