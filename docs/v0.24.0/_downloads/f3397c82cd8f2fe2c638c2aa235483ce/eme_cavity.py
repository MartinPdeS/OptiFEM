"""
Sweep a Fabry–Pérot cavity
==========================

Keep the transverse solves fixed while changing a layer thickness.
Both internal reflections enter the power transmission.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/eme_cavity.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1.55e-6  # m
mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
solver = fem.MaxwellSolver(space=mesh, order=2)
port = solver.solve(wavelength=wavelength, target_index=1.4, refractive_index=1.45)
layer = solver.solve(wavelength=wavelength, target_index=1.96, refractive_index=2.0)
lengths = np.linspace(0, 2e-6, 81)
power = []
for length in lengths:
    response = fem.eigenmode_expansion(sections=[port, layer, port], lengths=[0, length, 0])
    power.append(response.transmission[0, 0])
print("Minimum transmission", min(power))
gallery_figure = go.Figure(go.Scatter(x=lengths * 1e6, y=power, mode="lines+markers", marker=dict(size=4)))
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Cavity length (µm)", yaxis_title="TE10 power transmission")
gallery_figure.update_yaxes(tickformat=".0%")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The uniform sections share this transverse grid.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
