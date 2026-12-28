"""
Resolve the loss of a dielectric cavity
=======================================

Find the lowest transverse resonance of a conducting box. A spatially constant complex permittivity scales every frequency by its inverse square root. Check the finite element frequency against the rectangular cavity solution.

The two coarse grids have comparable frequency error near 1%.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/vector_cavity.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

epsilon = 2 + 0.02j
exact = 299792458 * np.hypot(1, 1 / 0.8) / (2e-6 * np.sqrt(epsilon))
for n in (3, 4):
    mesh = fem.box_mesh(size=(1e-6, 0.8e-6, 0.6e-6), shape=(n, n, n))
    model = fem.MaxwellVolume(mesh=mesh, permittivity=epsilon)
    mode = model.modes(target=exact, count=1)
    print(n, "relative error", abs(mode.frequency[0] / exact - 1), "material Q", mode.quality[0])
points = mesh.points[mesh.cells].mean(1) * 1e6
field = np.linalg.norm(model.electric(values=mode.integrals[:, 0]), axis=1)
gallery_figure = go.Figure(go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers", marker=dict(size=5, color=field / field.max(), colorscale="Inferno", colorbar_title="Relative |E|")))
gallery_figure.update_layout(template="plotly_white", scene=dict(xaxis_title="x (µm)", yaxis_title="y (µm)", zaxis_title="z (µm)", aspectmode="data"))
gallery_figure

# %%
# The field concentrates away from the conducting side walls. Only material
# absorption contributes to decay because no power escapes through the box.

mesh_view = grid_figure(space=mesh)
mesh_view
