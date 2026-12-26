"""
Tune a silicon microring with heat
==================================

A distributed heater deposits 0.2 mW in the core. Compare the optical notch before and after heating. The oxide column has insulated sides, so this estimate excludes lateral heat spreading.

The tolerance band spans ±10 nm.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/heated_ring.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

ring = fem.Microring()
for sectors in (24, 48, 96):
    result = ring.study(power=0.2e-3, sectors=sectors)
    print(sectors, "sectors, mean rise (K)", result["rise"], "balance (W)", result["thermal_balance"])
print("Robust gap (nm)", result["optimal_gap"] * 1e9, "worst leakage", result["worst_power"])
gallery_figure = go.Figure()
for key, label, color in [("baseline", "Cold", "#13847f"), ("transmission", "Heated", "#db6023")]:
    gallery_figure.add_scatter(x=np.array(result["wavelength"]) * 1e9, y=result[key], mode="lines", name=label, line=dict(width=3, color=color))
gallery_figure.update_layout(template="plotly_white", xaxis_title="Wavelength (nm)", yaxis_title="Through power fraction")
gallery_figure

# %%
# Heating increases the optical path and shifts the notch to longer wavelengths.
# The bus enters through calibrated coupling coefficients only. The mesh
# below resolves the thermal column at the coarsest angular resolution.

mesh = ring.thermal_mesh(sectors=24)
mesh_view = grid_figure(space=mesh)
mesh_view
