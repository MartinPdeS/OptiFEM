"""
Choose an absorber for a leaky slab
===================================

Compare PML widths and peak stretches with mesh and domain checks.
A score below one indicates that all requested tolerances passed.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/pml_search.png'

import plotly.graph_objects as go
import OptiFEM as fem

slab = fem.Waveguide(size=(1.6e-6, 100e-9), background=3.48)
for side in (-1, 1):
    slab.add_rectangle(name=str(side), width=200e-9, height=100e-9, position=(side * 300e-9, 0), material=1.44)
search = slab.optimize_pml(wavelength=1550e-9, target_index=3.2, order=2, thicknesses=[(600e-9, 0), (800e-9, 0)], strengths=[3, 4], resolutions=[20, 32, 48], index_tolerance=1e-4, loss_tolerance=400)
print(search.verification.report())
assert search.verification.converged
labels = [f"{width[0] * 1e9:.0f} nm · {strength:g}" for width, strength, score in search.scores]
gallery_figure = go.Figure(go.Bar(x=labels, y=[score for width, strength, score in search.scores], marker_color="#465bc2"))
gallery_figure.add_hline(y=1, line_dash="dash")
gallery_figure.update_layout(xaxis_title="Width · peak stretch", yaxis_title="Worst normalized change", template="plotly_white")
gallery_figure
