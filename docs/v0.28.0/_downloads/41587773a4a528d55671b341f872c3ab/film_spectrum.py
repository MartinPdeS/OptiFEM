"""
Find a dielectric film's transmission peak
==============================================

A 400 nm film of index 1.6 fits one optical half wavelength at 1280 nm.
Follow the peak through 33 full-wave solves. The two ports are in air,
the side walls select a TEM wave and all materials are lossless.
The lower plot shows the signed error against the exact plane-wave result.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/film_spectrum.png'

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelengths = np.linspace(800, 1600, 33) * 1e-9  # m
thickness = 400e-9  # m
index = 1.6
mesh = fem.box_mesh(size=(180e-9, 180e-9, 1.2e-6), shape=(5, 5, 49))
depth = mesh.points[mesh.cells, 2].mean(axis=1)
permittivity = np.where(abs(depth - 600e-9) < thickness / 2, index**2, 1.0)

# %%
# The 25 nm axial spacing puts each interface on a mesh plane. Reuse
# the curl, mass and port integrals while changing the vacuum wavelength.
# Refine the transverse and axial spacing together to improve the spectrum.

responses = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=wavelengths, permittivity=permittivity)
transmission = np.abs([result.s21 for result in responses]) ** 2
reflection = np.abs([result.s11 for result in responses]) ** 2
phase = 2 * np.pi * index * thickness / wavelengths
reference = 1 / (1 + ((index**2 - 1) / (2 * index)) ** 2 * np.sin(phase) ** 2)
error = transmission - reference
print("Maximum absolute transmission error", max(abs(error)))
print("Maximum power imbalance", max(abs(1 - transmission - reflection)))
np.testing.assert_allclose(transmission, reference, rtol=0, atol=0.02)

gallery_figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.09)
gallery_figure.add_trace(go.Scatter(x=wavelengths * 1e9, y=reference, name="Exact film", mode="lines", line=dict(color="#163559", width=3)), row=1, col=1)
gallery_figure.add_trace(go.Scatter(x=wavelengths * 1e9, y=transmission, name="3D FEM", mode="markers", marker=dict(color="#dc5629", size=7, symbol="diamond-open")), row=1, col=1)
gallery_figure.add_trace(go.Bar(x=wavelengths * 1e9, y=100 * error, marker_color="#087e82", name="FEM − exact", showlegend=False), row=2, col=1)
gallery_figure.add_vline(x=2 * index * thickness * 1e9, line_dash="dot", line_color="#677c96", row=1, col=1)
gallery_figure.update_yaxes(title_text="Transmitted power", tickformat=".0%", row=1, col=1)
gallery_figure.update_yaxes(title_text="Error (pp)", zerolinecolor="#163559", row=2, col=1)
gallery_figure.update_xaxes(title_text="Vacuum wavelength (nm)", row=2, col=1)
gallery_figure.update_layout(template="plotly_white", hovermode="x unified", legend=dict(orientation="h", y=1.16), margin=dict(l=75, r=20, t=55, b=55))
gallery_figure

# %%
# A small imbalance can coexist with a visible spectral shift. The lower
# axis measures transmission error in percentage points (pp).

# %%
# Finite-element grid
# -------------------
#
# All wavelengths use this mesh. The film boundaries follow grid planes.
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=mesh, horizontal=True)
mesh_view
