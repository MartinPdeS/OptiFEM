"""
Choose an absorber for a leaky slab
===================================

Compare PML widths and peak stretches with mesh and domain checks.
A score below one indicates that all requested tolerances passed.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/pml_search.png'

import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

slab = fem.Waveguide(size=(1.6e-6, 100e-9), background=3.48)
for side in (-1, 1):
    slab.add_rectangle(name=str(side), width=200e-9, height=100e-9, position=(side * 300e-9, 0), material=1.44)
search = slab.optimize_pml(wavelength=1550e-9, target_index=3.2, order=2, thicknesses=[(600e-9, 0), (800e-9, 0)], strengths=[3, 4], resolutions=[20, 32, 48], index_tolerance=1e-4, loss_tolerance=400)
print(search.verification.report())
assert search.verification.converged
labels = [f"{width[0] * 1e9:.0f} nm · {strength:g}" for width, strength, score in search.scores]
gallery_figure = go.Figure(go.Bar(x=labels, y=[score for width, strength, score in search.scores], marker_color=["#0a7584" if score <= 1 else "#c8572b" for _, _, score in search.scores]))
gallery_figure.add_hline(y=1, line_dash="dash")
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Width · peak stretch", yaxis_title="Worst normalized change")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# This is the finest baseline mesh for the selected absorber.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=search.verification.modes.space)
mesh_view
