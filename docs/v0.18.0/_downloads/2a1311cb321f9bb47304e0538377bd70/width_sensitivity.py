"""
Check a fabrication derivative
==============================

Use fixed mesh connectivity to isolate the TE10 width derivative.
Compare against the analytical dispersion relation at five widths.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/width_sensitivity.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1550e-9  # m
widths = np.linspace(1.6e-6, 2.4e-6, 5)


def solve(*, width):
    """Return one conducting-guide mode at a width in m."""
    mesh = fem.rectangle_mesh(size=(width, 1e-6), shape=(12, 6))
    return fem.solve_vector_modes(space=mesh, wavelength=wavelength, target_index=0.92, refractive_index=1, order=2)


estimates = []
for width in widths:
    derivative = fem.sensitivity(solve=solve, parameters={"width": width}, steps={"width": 2e-9})["width"]
    estimates.append(derivative.effective_indices[0].real)
exact = (wavelength / (2 * widths)) ** 2 / (widths * np.sqrt(1 - (wavelength / (2 * widths)) ** 2))
print("Maximum relative error", max(abs(estimates / exact - 1)))
gallery_figure = go.Figure(go.Scatter(x=widths * 1e6, y=exact * 1e-6, name="Analytical", mode="lines"))
gallery_figure.add_scatter(x=widths * 1e6, y=np.array(estimates) * 1e-6, name="FEM", mode="markers", marker_symbol="diamond-open", marker_size=10)
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Width (µm)", yaxis_title="Index derivative (1/µm)")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The central width is 2 µm. Each perturbation rescales the same connectivity.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=solve(width=widths[2]).space)
mesh_view
