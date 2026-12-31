"""
Build a three-pair Bragg reflector
==================================

Stack alternating quarter-wave layers of index 2 and 1 in an air-filled
TEM guide. Run two frequencies concurrently and locate the reflection
band. Each 125 nm high-index layer and 250 nm air gap adds a half wave
of optical path at 1 µm.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/bragg_scan.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelengths = np.linspace(780, 1380, 25) * 1e-9  # m
mesh = fem.box_mesh(size=(120e-9, 120e-9, 1.625e-6), shape=(5, 5, 66))
depth = mesh.points[mesh.cells, 2].mean(axis=1)
layer = np.floor((depth - 250e-9) / 125e-9).astype(int)
dielectric = np.where((layer >= 0) & (layer < 9) & (layer % 3 == 0), 4.0, 1.0)
waves = np.append(wavelengths, 1e-6)
responses = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=waves, permittivity=dielectric, jobs=2)
reflection = np.abs([r.s11 for r in responses]) ** 2
transmission = np.abs([r.s21 for r in responses]) ** 2
exact = ((2**6 - 1) / (2**6 + 1)) ** 2
print("Reflectance at 1 µm, FEM and exact", reflection[-1], exact)
np.testing.assert_allclose(reflection[-1], exact, atol=0.01)
np.testing.assert_allclose(reflection + transmission, 1, atol=2e-5)

# %%
# The last case samples the exact design wavelength separately. The
# impedance ratio at the center is 2 raised to twice the pair count.
# Try removing the last high-index layer and update the reference exponent.

gallery_figure = go.Figure()
for name, power in [("Reflection", reflection), ("Transmission", transmission)]:
    gallery_figure.add_scatter(x=wavelengths * 1e9, y=power[:-1], mode="lines+markers", name=name)
gallery_figure.add_scatter(x=[1000], y=[exact], mode="markers", marker=dict(symbol="star", size=15), name="Design point")
gallery_figure.update_layout(xaxis_title="Vacuum wavelength (nm)", yaxis=dict(title="Power fraction", tickformat=".0%"), hovermode="x unified")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=mesh, horizontal=True)
mesh_view
