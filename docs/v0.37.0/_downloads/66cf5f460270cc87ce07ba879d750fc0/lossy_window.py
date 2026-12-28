"""
Track energy through a lossy window
===================================

A 300 nm absorbing window interrupts a 1.2 µm air channel. Where does
the incident power go? Compare two loss levels using element-by-element
Maxwell GMRES, then check the electric field against sparse LU.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/lossy_window.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.box_mesh(size=(0.2e-6, 0.2e-6, 1.2e-6), shape=(3, 3, 17))
depth = mesh.points[mesh.cells, 2].mean(axis=1)
inside = abs(depth - 0.6e-6) < 0.15e-6
slices = np.floor(depth / 75e-9).astype(int)
losses = [0, 0.05, 0.15]
profiles = []
for loss in losses:
    material = np.where(inside, (1.6 + 1j * loss) ** 2, 1.0)
    settings = dict(mesh=mesh, permittivity=material, wavelength=1.3e-6)
    result = fem.solve_maxwell_3d(**settings, solver="matrix_free", rtol=1e-9)
    reference = fem.solve_maxwell_3d(**settings, solver="direct")
    np.testing.assert_allclose(result.electric, reference.electric, atol=1e-7)
    power = 1 - abs(result.s11) ** 2 - abs(result.s21) ** 2
    print("Index loss", loss, "missing TEM fraction", power, "residual", result.residual)
    assert -1e-3 < power < 1 and (loss > 0 or abs(power) < 1e-3)
    intensity = np.sum(abs(result.electric) ** 2, axis=1)
    profiles.append(np.bincount(slices, weights=intensity) / np.bincount(slices))

# %%
# Each plotted value averages equal-volume tetrahedra within a 75 nm
# slab. Reflections generate standing waves. Squared field amplitude can
# exceed one even in a passive device. Port balance measures net power.

gallery_figure = go.Figure()
for loss, profile in zip(losses, profiles):
    gallery_figure.add_scatter(x=(np.arange(16) + 0.5) * 75, y=profile, name=f"κ = {loss}", mode="lines+markers")
gallery_figure.add_vrect(x0=450, x1=750, fillcolor="#e7a448", opacity=0.18, line_width=0, annotation_text="Window")
gallery_figure.update_layout(xaxis_title="Depth (nm)", yaxis_title="Mean |E/Eᵢ|²", hovermode="x unified")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=mesh, horizontal=True)
mesh_view
