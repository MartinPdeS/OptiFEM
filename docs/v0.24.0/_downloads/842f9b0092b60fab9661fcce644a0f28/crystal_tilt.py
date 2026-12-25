"""
Tilt a uniaxial crystal
=======================

Rotate the optic axis from z toward x. The resulting tensor includes
both xz and zx components. Track the mode with an electric overlap check.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/crystal_tilt.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

angles = np.linspace(0, 90, 10)
results = []
for angle in np.deg2rad(angles):
    crystal = fem.AnisotropicMaterial.uniaxial(ordinary_index=1.5, extraordinary_index=1.6, optical_axis=(np.sin(angle), 0, np.cos(angle)))
    guide = fem.Waveguide(size=(1e-6, 2e-6), background=crystal, resolution=10)
    results.append(guide.solve(wavelength=1.55e-6, target_index=1.5, order=2))
tracked = fem.track_modes(results=results, minimum_overlap=0.95)
print("Final index", tracked[-1].effective_indices[0])
gallery_figure = go.Figure(go.Scatter(x=angles, y=[mode.effective_indices[0].real for mode in tracked], mode="lines+markers"))
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Tilt from z (degrees)", yaxis_title="Real effective index")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The final tilt uses this cross section.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=tracked[-1].space)
mesh_view
