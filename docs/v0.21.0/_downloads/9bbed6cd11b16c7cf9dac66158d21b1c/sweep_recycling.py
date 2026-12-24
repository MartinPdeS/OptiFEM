"""
Measure the effect of warm starts
=================================

Count subspace iterations for a small wavelength change. The factors
are recomputed at each wavelength, so iteration counts alone do not
measure the total runtime.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/sweep_recycling.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=12)
waves = np.linspace(1540, 1560, 9) * 1e-9  # m
gallery_figure = go.Figure()
for warm, label in [(False, "Independent"), (True, "Recycled")]:
    modes = guide.sweep(wavelengths=waves, target_index=0.92, order=2, warm_start=warm)
    gallery_figure.add_bar(x=waves * 1e9, y=[mode.iterations for mode in modes], name=label)
    print(label, "final index", modes[-1].effective_indices[0])
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Vacuum wavelength (nm)", yaxis_title="Subspace iterations")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=modes[-1].space)
mesh_view
