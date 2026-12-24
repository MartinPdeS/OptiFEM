"""
Find the fundamental vector mode
================================

An empty metal waveguide gives a benchmark with no fitted parameters.
The TE10 field has one intensity maximum across the width and vanishes
on the two side walls.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/vector_waveguide.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

width, height = 2e-6, 1e-6  # m
wavelength = 1.55e-6  # m
exact = np.sqrt(1 - (wavelength / (2 * width)) ** 2)
for divisions in (4, 8, 16):
    space = fem.rectangle_mesh(size=(width, height), shape=(2 * divisions, divisions))
    mode = fem.solve_vector_modes(space=space, wavelength=wavelength, refractive_index=1, target_index=0.92)
    error = abs(mode.effective_indices[0] - exact)
    print(f"{len(space.cells):4d} triangles   index error {error:.3g}   residual {mode.residuals[0]:.2g}")
assert error < 2.3e-5

# %%
# Each colored triangle shows the electric intensity evaluated at its
# centroid. The horizontal and vertical axes are in micrometers.
x, y = space.points.T * 1e6
i, j, k = space.cells.T
intensity = np.sum(abs(mode.electric[:, :, 0]) ** 2, axis=1)
surface = go.Mesh3d(x=x, y=y, z=np.zeros_like(x), i=i, j=j, k=k, intensity=intensity, intensitymode="cell", colorscale="Inferno", lighting=dict(ambient=1, diffuse=0, specular=0), colorbar=dict(title="|E|² (V²/m²)"))
gallery_figure = go.Figure(surface)
gallery_figure.update_layout(scene=dict(camera=dict(eye=dict(x=0, y=0, z=1.05), up=dict(x=0, y=1, z=0), projection=dict(type="orthographic")), aspectmode="data", xaxis_title="x (µm)", yaxis_title="y (µm)", zaxis_visible=False), margin=dict(l=0, r=0, t=0, b=0))
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# This is the finest of the three grids.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=space)
mesh_view
