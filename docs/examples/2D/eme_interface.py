"""
Resolve a multimode index step
==============================

Match two conducting waveguides at a dielectric step. Their first
two orthogonal TE modes have different impedances and preserve parity.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/eme_interface.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1.55e-6  # m
mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
solver = fem.MaxwellSolver(space=mesh, order=2)
ports = [solver.solve(wavelength=wavelength, target_index=index - 0.05, refractive_index=index, count=2) for index in (1.45, 2.0)]
step = fem.eigenmode_expansion(sections=ports, lengths=[0, 0])
print("Maximum field mismatch", step.mismatch.max())
np.testing.assert_allclose(step.power_error, 0, atol=1e-10)
labels = ["Left TE10", "Left TE01", "Right TE10", "Right TE01"]
gallery_figure = go.Figure(go.Heatmap(z=abs(step.scattering) ** 2, x=labels, y=labels, colorscale=["#edf6f7", "#0c7180", "#133c58"], xgap=3, ygap=3, texttemplate="%{z:.3f}", showscale=False))
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Incident mode", yaxis_title="Outgoing mode")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Both sides of the discontinuity share this transverse grid.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
