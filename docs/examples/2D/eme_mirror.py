"""
Build a finite Bragg mirror
===========================

Alternate quarter-wave sections using each mode’s guided wavelength.
Observe reflection from the port as more periods are added.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/eme_mirror.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1.55e-6  # m
mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
solver = fem.MaxwellSolver(space=mesh, order=2)
port = solver.solve(wavelength=wavelength, target_index=1.4, refractive_index=1.45)
layer = solver.solve(wavelength=wavelength, target_index=1.96, refractive_index=2.0)
pair_lengths = wavelength / (4 * np.array([layer.effective_indices[0].real, port.effective_indices[0].real]))
periods = np.arange(1, 11)
reflected = []
for count in periods:
    stack = fem.eigenmode_expansion(sections=[port] + [layer, port] * int(count), lengths=np.r_[0, np.tile(pair_lengths, count)])
    reflected.append(stack.reflection[0, 0])
print("Ten-period reflection", reflected[-1])
gallery_figure = go.Figure(go.Bar(x=periods, y=reflected, marker_color="#137f88"))
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Layer pairs", yaxis_title="TE10 reflected power fraction")
gallery_figure.update_yaxes(tickformat=".0%")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Each layer uses the same transverse mesh.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
