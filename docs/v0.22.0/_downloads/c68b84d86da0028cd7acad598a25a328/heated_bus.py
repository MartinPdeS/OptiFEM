"""
Switch off a microring heater
=============================

Can an illuminated ring cool back to ambient when the electrical
heater turns off? Couple a planar electric field to steady heat transfer.
Absorption raises temperature, which feeds back into the refractive index.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/heated_bus.png'

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import OptiFEM as fem
from OptiFEM.plotting import grid_figure
from OptiFEM.laboratory import run_experiment

reports = []
for power in (0, 100):  # W/m of out-of-plane depth
    report = run_experiment(study="ring", parameters=dict(heater=power, wavelength=1550, drive=0.5))
    metrics = report["metrics"]
    np.testing.assert_allclose(metrics["Removed (W/m)"], power + metrics["Absorbed (W/m)"], rtol=1e-8)
    print(power, "W/m, peak temperature rises (K)", list(zip(report["levels"], report["values"])))
    reports.append(report)
assert reports[1]["values"][-1] > reports[0]["values"][-1] > 0
mesh = fem.rectangle_mesh(size=(4e-6, 4e-6), shape=(80, 80))
axis = np.linspace(0, 4, len(report["maps"]["Temperature rise (K)"]))  # µm

# %%
# The maps have independent scales. Compare their color bars. Optical
# absorption alone raises the temperature, especially in the bus. The
# heater concentrates dissipation in the ring. Refine both fields before
# using the single-polarization result to predict a resonant wavelength.

gallery_figure = make_subplots(rows=1, cols=2, subplot_titles=("Optical heating only", "With 100 W/m heater"), horizontal_spacing=0.2)
for column, result in enumerate(reports, start=1):
    gallery_figure.add_trace(go.Heatmap(x=axis, y=axis, z=result["maps"]["Temperature rise (K)"], colorscale="Inferno", zmin=0, colorbar=dict(title="K", thickness=12, x=[0.4, 1][column - 1])), row=1, col=column)
    gallery_figure.update_yaxes(scaleanchor="x" if column == 1 else "x2", row=1, col=column)
gallery_figure.update_xaxes(title_text="x (µm)")
gallery_figure.update_yaxes(title_text="y (µm)", row=1, col=1)
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=mesh)
mesh_view
