"""
Shape a 70/30 photonic mode splitter
====================================

Convert a single guided input into a prescribed mixture of two output
modes. Compare the inverse-designed dielectric with the field it produces
at 1 µm. Both modes leave through the same conducting channel.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/splitter_design.png'

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import OptiFEM as fem
from OptiFEM.plotting import grid_figure
from OptiFEM.laboratory import run_experiment

report = run_experiment(study="splitter", parameters=dict(target=70, smoothing=160, steps=10))
metrics = report["metrics"]
print("Output fractions and total balance", metrics)
print("Initial and final power objective", report["values"][0], report["values"][-1])
np.testing.assert_allclose(metrics["All ports (%)"], 100, atol=1e-8)
np.testing.assert_allclose([metrics["Mode 1 (%)"], metrics["Mode 2 (%)"]], [70, 30], atol=1)
assert report["values"][-1] < report["values"][0]
mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(24, 16))
field = np.array(report["maps"]["Normalized |E|"])
fill = np.array(report["maps"]["Fill fraction · nodal average"])
x = np.linspace(0, 2, field.shape[1])
y = np.linspace(0, 1.2, len(field))

# %%
# Left shows the smoothed dielectric fraction and right shows the
# field magnitude normalized to its peak. Both use a zero-to-one scale.
# Change the filter radius to investigate how fabrication smoothing
# affects the power error. The optimization permits intermediate densities.

gallery_figure = make_subplots(rows=1, cols=2, subplot_titles=("Dielectric fraction", "Normalized |E|"), shared_yaxes=True, horizontal_spacing=0.06)
for column, data in enumerate([fill, field], start=1):
    gallery_figure.add_trace(go.Heatmap(x=x, y=y, z=data, coloraxis="coloraxis"), row=1, col=column)
gallery_figure.update_layout(coloraxis=dict(colorscale="Viridis", cmin=0, cmax=1))
gallery_figure.update_xaxes(title_text="Length (µm)")
gallery_figure.update_yaxes(title_text="Height (µm)", row=1, col=1)
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=mesh)
mesh_view
