"""
Compare angular phase classes
=============================

The same target index selects different eigenvalues in different cyclic
classes. Opposite helical orders form pairs in this reciprocal fiber.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/angular_classes.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

fiber = fem.geometries.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=np.hypot(1.444023621703261, 0.14), cladding=1.444023621703261, resolution=4)
wavelength = 1550e-9  # m
orders = np.arange(-2, 3)
indices = []
for harmonic in orders:
    modes = fiber.solve(wavelength=wavelength, target_index=1.4475, order=2, rotation=fem.Rotation(sectors=6, harmonic=int(harmonic)))
    indices.append(modes.effective_indices[0].real)
print(indices)
gallery_figure = go.Figure(go.Scatter(x=orders, y=indices, mode="markers", marker=dict(size=13, color="#106b80")))
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Angular order m", yaxis_title="Real effective index")
gallery_figure.add_hline(y=1.444023621703261, line_dash="dot", line_color="#cb5327", annotation_text="Cladding", annotation_position="top left")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The last angular class uses this one-sixth sector.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=modes.space)
mesh_view
