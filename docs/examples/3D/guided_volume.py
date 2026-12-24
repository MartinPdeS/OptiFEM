"""
Measure reflections in a straight guide
=======================================

A rectangular metal guide supports one propagating mode at a wavelength of 1 µm. In a uniform guide all power should reach the other end. Track the small reflected amplitude with mesh refinement.

The guide is 0.5 µm long.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/guided_volume.png'

import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

errors = []
counts = []
for n in (3, 4, 5, 6):
    mesh = fem.box_mesh(size=(0.75e-6, 0.4e-6, 0.5e-6), shape=(n, n, 2 * n))
    ports = fem.MaxwellVolume(mesh=mesh, port_axis=2).ports(wavelength=1e-6)
    errors.append(abs(ports.scattering[0, 0]))
    counts.append(len(mesh.cells))
    print("Power balance", sum(abs(ports.scattering[:, 0]) ** 2))
gallery_figure = go.Figure(go.Scatter(x=counts, y=errors, mode="lines+markers", line=dict(width=3, color="#007e92"), marker=dict(size=10)))
gallery_figure.update_layout(template="plotly_white", xaxis_title="Tetrahedra", yaxis_title="Reflected amplitude |S₁₁|", yaxis_type="log")
gallery_figure

# %%
# Energy conservation alone cannot detect spurious reflections.
# The residual reflection tests phase matching at the two end caps.

mesh_view = grid_figure(space=mesh)
mesh_view
