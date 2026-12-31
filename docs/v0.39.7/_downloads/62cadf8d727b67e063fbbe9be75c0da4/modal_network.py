"""
Join two guided-mode cavities
=============================

Use two conducting guide modes as ports. Chain the output of one
dielectric insert to the input of another. Compare a phase-sensitive
complex transmission with a single five-section calculation. The
mode expansion omits radiation and evanescent waves.

Change the insert thickness and track the shift of the first transmission maximum.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/modal_network.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
solver = fem.MaxwellSolver(space=mesh, order=2)
a, b = [solver.solve(wavelength=1.55e-6, target_index=n - 0.05, count=2, refractive_index=n) for n in (1.45, 2)]
lengths = np.linspace(0, 1.8, 45) * 1e-6
power = []
for gap in lengths:
    half = fem.eigenmode_expansion(sections=[a, b, a], lengths=[gap / 2, 0.22e-6, gap / 2])
    matrix = fem.connect_ports(scattering=[half.scattering] * 2, links=[(2, 4), (3, 5)])
    full = fem.eigenmode_expansion(sections=[a, b, a, b, a], lengths=[gap / 2, 0.22e-6, gap, 0.22e-6, gap / 2])
    np.testing.assert_allclose(matrix, full.scattering, atol=1e-8)
    power.append(abs(matrix[2:, :2].diagonal()) ** 2)
gallery_figure = go.Figure()
for number, curve in enumerate(np.array(power).T):
    gallery_figure.add_scatter(x=lengths * 1e6, y=curve, name=f"Channel {number + 1}")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Insert separation (µm)", yaxis_title="Transmitted power fraction", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Inspect the final mesh used in this experiment.

mesh_view = grid_figure(space=mesh)
mesh_view
