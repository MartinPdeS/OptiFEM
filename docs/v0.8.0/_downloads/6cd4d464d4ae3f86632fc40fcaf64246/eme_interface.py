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

wavelength = 1.55e-6  # m
mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
solver = fem.MaxwellSolver(space=mesh, order=2)
ports = [solver.solve(wavelength=wavelength, target_index=index - 0.05, refractive_index=index, count=2) for index in (1.45, 2.0)]
step = fem.eigenmode_expansion(sections=ports, lengths=[0, 0])
print("Maximum field mismatch", step.mismatch.max())
np.testing.assert_allclose(step.power_error, 0, atol=1e-10)
labels = ["Left TE10", "Left TE01", "Right TE10", "Right TE01"]
gallery_figure = go.Figure(go.Heatmap(z=abs(step.scattering) ** 2, x=labels, y=labels, colorscale="Viridis", texttemplate="%{z:.3f}", colorbar=dict(title="Power")))
gallery_figure.update_layout(xaxis_title="Incident mode", yaxis_title="Outgoing mode")
gallery_figure
