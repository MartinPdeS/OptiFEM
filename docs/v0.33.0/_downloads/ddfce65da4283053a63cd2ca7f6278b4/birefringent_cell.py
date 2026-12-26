"""
Rotate a birefringent crystal
=============================

Send an in-plane Bloch wave along x and rotate the optical axes.
For a longitudinal magnetic field the inverse permittivity along y
sets the squared phase speed. Check that the off-diagonal terms of the
rotated tensor are retained.

Set equal principal permittivities and check that rotating the tensor leaves the speed unchanged.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/birefringent_cell.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(1e-6, 1e-6), shape=(8, 8))
angles = np.linspace(0, 90, 16)
speed = []
for angle in np.deg2rad(angles):
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    tensor = rotation @ np.diag([2, 4]) @ rotation.T
    result = fem.PlanarMaxwell(mesh=mesh, polarization="Hz", permittivity=tensor).solve(wavevector=[1e6, 0], count=1)
    speed.append(result.frequency[0].real * 2 * np.pi / 1e6 / 299792458)
exact = np.sqrt(0.25 + 0.25 * np.sin(np.deg2rad(angles)) ** 2)
np.testing.assert_allclose(speed, exact, rtol=0.003)
gallery_figure = go.Figure()
gallery_figure.add_scatter(x=angles, y=exact, mode="lines", name="Tensor prediction")
gallery_figure.add_scatter(x=angles, y=speed, mode="markers", name="FEM")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Axis rotation (degrees)", yaxis_title="Phase velocity / c", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Inspect the final mesh used in this experiment.

mesh_view = grid_figure(space=mesh)
mesh_view
