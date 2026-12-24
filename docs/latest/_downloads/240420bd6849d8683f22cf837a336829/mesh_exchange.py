"""
Transfer a hot spot across two grids
====================================

Map temperature from a thermal section to a finer optical grid.
Send a distributed optical load back with the transpose map. Verify
that the total power and the discrete work are preserved even when
the grid planes do not coincide.

Move the hot spot onto a thermal grid vertex and compare the interpolation error at its peak.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/mesh_exchange.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(12, 8))
optical = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(53, 25))
transfer = fem.FieldTransfer(source=mesh, target=optical)
temperature = 300 + 40 * np.exp(-np.sum((mesh.points - [0.85e-6, 0.5e-6]) ** 2, axis=1) / (0.3e-6) ** 2)
mapped = transfer.apply(values=temperature)
loads = optical.mass() @ np.exp(-np.sum((optical.points - [1.1e-6, 0.5e-6]) ** 2, axis=1) / (0.2e-6) ** 2)
loads *= 1e-3 / loads.sum()
returned = transfer.transpose(loads=loads)
np.testing.assert_allclose(returned.sum(), 1e-3)
np.testing.assert_allclose(temperature @ returned, mapped @ loads)
gallery_figure = go.Figure()
for y in (0.25, 0.5, 0.75):
    row = np.isclose(optical.points[:, 1] * 1e6, y)
    gallery_figure.add_scatter(x=optical.points[row, 0] * 1e6, y=mapped[row], name=f"y = {y} µm")
gallery_figure.add_scatter(x=optical.points[row, 0] * 1e6, y=300 + 40 * np.exp(-(((optical.points[row, 0] * 1e6 - 0.85) / 0.3) ** 2)), name="Exact centre", line_dash="dot")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Position (µm)", yaxis_title="Temperature (K)", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Inspect the final mesh used in this experiment.

mesh_view = grid_figure(space=mesh)
mesh_view
