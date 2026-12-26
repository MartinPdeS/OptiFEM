"""
Find a fiber alignment tolerance
================================

A fiber faces a 640 nm period grating coupler. At 1550 nm, how far
can it miss the best position before losing 1 dB? Scan lateral offset
and tilt together for a Gaussian mode of radius 5.2 µm.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/alignment_budget.png'

import numpy as np
import plotly.graph_objects as go
from OptiFEM.laboratory import run_experiment

report = run_experiment(study="grating", parameters=dict(period=640, angle=10, offset=0))
overlap = np.array(report["maps"]["Mode overlap (%)"])
tilt = np.linspace(-5, 30, overlap.shape[1])  # degrees
offset = np.linspace(-10, 10, len(overlap))  # µm
row, column = np.unravel_index(overlap.argmax(), overlap.shape)
match = np.degrees(np.arcsin(2.6 - 1550 / 640))
np.testing.assert_allclose(tilt[column], match, atol=0.126)
loss = -10 * np.log10(overlap / overlap.max())
accepted = offset[loss[:, column] <= 1]
print("At", tilt[column], "degrees, sampled offset range (µm)", accepted[[0, -1]])

# %%
# The white line encloses points within 1 dB of the best sampled
# overlap. The aperture leaks most strongly near its entrance. This
# shifts the optimum offset even when the phase is matched. Back
# reflections and downward radiation are excluded.

gallery_figure = go.Figure(go.Heatmap(x=tilt, y=offset, z=overlap, colorscale="Viridis", colorbar_title="Power (%)"))
gallery_figure.add_contour(x=tilt, y=offset, z=loss, contours=dict(start=1, end=1, size=1, coloring="none"), line=dict(color="white", width=2), showscale=False, name="1 dB boundary", hoverinfo="skip")
gallery_figure.add_scatter(x=[tilt[column]], y=[offset[row]], mode="markers", marker=dict(symbol="x", color="#122744", size=10), showlegend=False)
gallery_figure.update_layout(xaxis_title="Fiber tilt (°)", yaxis_title="Lateral offset (µm)")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# The best sampled tilt is 10.25°. Try shifting the fiber toward the
# entrance before changing the grating period.
