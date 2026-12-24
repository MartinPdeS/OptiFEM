"""
Measure loss in a sealed cavity
===============================

A uniform dielectric fills a 2 by 1 µm conducting box. For the lowest
longitudinal electric mode, compare the complex frequency with the
separable standing wave. The quality factor includes material loss only.

Halve the imaginary permittivity and check that the material Q approximately doubles.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/lossy_cavity.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

epsilon = 2 + 0.02j
reference = 299792458 / 2 * np.sqrt((1 / (2e-6) ** 2 + 1 / (1e-6) ** 2) / epsilon)
errors = []
gallery_figure = go.Figure()
for nodes in (7, 11, 17):
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(nodes, nodes))
    mode = fem.PlanarMaxwell(mesh=mesh, permittivity=epsilon).solve(count=1)
    errors.append(abs(mode.frequency[0] / reference - 1))
    print(nodes, mode.frequency[0] * 1e-12, "THz, Q", mode.quality[0])
    x, y = mesh.points.T * 1e6
    mid = np.isclose(y, 0.5)
    gallery_figure.add_scatter(x=x[mid], y=abs(mode.fields[mid, 0]) ** 2, mode="markers", name=f"{nodes} × {nodes}")
assert errors[2] < errors[1] < errors[0]
line = np.linspace(0, 2, 200)
gallery_figure.add_scatter(x=line, y=np.sin(np.pi * line / 2) ** 2, line_dash="dot", name="Exact centre line")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Position (µm)", yaxis_title="Normalized |Ez|²", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Inspect the final mesh used in this experiment.

mesh_view = grid_figure(space=mesh)
mesh_view
