"""
Match a Gaussian launch to a fiber
==================================

Find a waist that maximizes the transverse electric projection on the
finite computational aperture. This ignores end-face reflections.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/fiber_launch.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

fiber = fem.geometries.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=np.hypot(1.444023621703261, 0.14), cladding=1.444023621703261, resolution=4)
wavelength = 1550e-9  # m
modes = fiber.solve(wavelength=wavelength, target_index=1.4475, count=2, order=2)
waists = np.linspace(2e-6, 8e-6, 31)
overlaps = [modes.gaussian_overlap(waist=waist)[0] for waist in waists]
print("Best sampled waist (µm)", waists[np.argmax(overlaps)] * 1e6)
gallery_figure = go.Figure(go.Scatter(x=waists * 1e6, y=overlaps, mode="lines+markers", marker_size=5))
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Gaussian field waist (µm)", yaxis_title="Squared projection")
best = int(np.argmax(overlaps))
gallery_figure.add_annotation(x=waists[best] * 1e6, y=overlaps[best], text=f"Best sample · {waists[best] * 1e6:.1f} µm", ax=0, ay=48, arrowcolor="#c8572b")
gallery_figure.update_yaxes(tickformat=".0%")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=modes.space)
mesh_view
