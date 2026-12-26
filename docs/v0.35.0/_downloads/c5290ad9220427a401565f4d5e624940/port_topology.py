"""
Split power between two guided modes
====================================

Design a dielectric insert in a conducting channel. Target equal transmitted powers at two nearby wavelengths, allowing a small error in the permittivity contrast.

The fabrication scenarios span ±2% contrast.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/port_topology.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(15, 10))
x, y = mesh.points[mesh.cells].mean(1).T
design = (abs(x - 1e-6) < 0.45e-6) & (y > 0.45e-6)
optimizer = fem.PortOptimizer(mesh=mesh, design=design, background=1, material=2, wavelengths=[1e-6, 1.02e-6], targets={2: 0.5, 3: 0.5}, radius=0.18e-6, variations=[-0.02, 0.02])
state = optimizer.optimize(initial=np.full(design.sum(), 0.37), iterations=6)
print("Power objective", state.history)
print("Channel powers", state.powers)
gallery_figure = go.Figure(go.Scatter(x=x[design] * 1e6, y=y[design] * 1e6, mode="markers", marker=dict(symbol="square", size=18, color=state.density, colorscale="Viridis", colorbar_title="Fraction")))
gallery_figure.update_layout(template="plotly_white", xaxis_title="Position (µm)", yaxis_title="Height (µm)")
gallery_figure

# %%
# Each marker samples a triangle in the design window. Intermediate
# fractions represent a continuous dielectric. Binarizing the design
# requires another solve to measure the change in performance.

mesh_view = grid_figure(space=mesh)
mesh_view
