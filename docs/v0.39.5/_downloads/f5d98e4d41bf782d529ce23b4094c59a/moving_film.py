"""
Read displacement from reflected phase
======================================

Track a 200 nm thick dielectric film as it moves through a guide.
The round trip to the film shifts reflected phase by twice the free-space
wavenumber times displacement. Preserve connectivity and update only
the cells touched by each moving interface.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/moving_film.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.box_mesh(size=(160e-9, 160e-9, 1.2e-6), shape=(3, 3, 49))
plan = fem.MaxwellGeometry(mesh=mesh)
depth = mesh.points[:, 2]
film = abs(mesh.points[mesh.cells, 2].mean(axis=1) - 600e-9) < 100e-9
permittivity = np.where(film, 1.7**2, 1)
wavelength = 1.3e-6  # m
shifts = np.linspace(-80, 80, 17) * 1e-9
amplitudes = []
for shift in shifts:
    points = mesh.points.copy()
    points[:, 2] += shift * np.interp(depth * 1e9, [0, 300, 500, 700, 900, 1200], [0, 0, 1, 1, 0, 0])
    moved = fem.FunctionSpace(points=points, cells=mesh.cells)
    plan.update(mesh=moved)
    amplitudes.append(plan.sweep(wavelengths=[wavelength], permittivity=permittivity)[0].s11)
phase = np.unwrap(np.angle(amplitudes))
phase -= phase[len(shifts) // 2]
expected = 4 * np.pi * shifts / wavelength
print("Last update", plan.updated_cells, "of", len(mesh.cells), "cells")
np.testing.assert_allclose(phase, expected, atol=0.015)
reference = fem.solve_maxwell_3d(mesh=moved, wavelength=wavelength, permittivity=permittivity)
np.testing.assert_allclose(amplitudes[-1], reference.s11, atol=1e-10)

# %%
# A full rebuild at the last displacement checks the cached geometry.
# The plot compares phase in degrees with the continuous propagation law.
# The grid below shows the final displaced film.

gallery_figure = go.Figure()
gallery_figure.add_scatter(x=shifts * 1e9, y=np.degrees(expected), mode="lines", name="Round-trip phase", line_width=3)
gallery_figure.add_scatter(x=shifts * 1e9, y=np.degrees(phase), mode="markers", name="Moving mesh", marker_size=9)
gallery_figure.update_layout(xaxis_title="Translation (nm)", yaxis_title="Reflected phase change (°)")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=moved, horizontal=True)
mesh_view
