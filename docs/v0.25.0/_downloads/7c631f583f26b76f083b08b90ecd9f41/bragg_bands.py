"""
Open a photonic stop band
=========================

Fold the dispersion of alternating dielectric layers into the first
Brillouin zone. At normal incidence the two lowest branches separate
near the zone edge. The thin transverse period pushes higher transverse
orders above the plotted bands. Compare against the empty lattice.

Set both indices to 1.775 and check that the zone-edge splitting closes under refinement.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/bragg_bands.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

period = 600e-9
mesh = fem.rectangle_mesh(size=(period, period / 5), shape=(17, 4))
x = mesh.points[mesh.cells, 0].mean(axis=1)
crystal = fem.PlanarMaxwell(mesh=mesh, permittivity=np.where(x < period / 2, 1.45**2, 2.1**2))
path = np.linspace(0, 1, 25)
vectors = np.column_stack((path * np.pi / period, np.zeros_like(path)))
bands = crystal.bands(wavevectors=vectors, count=3).real * 1e-12
print("Zone edge splitting (THz)", bands[-1, 1] - bands[-1, 0])
assert bands[-1, 1] > 1.1 * bands[-1, 0]
gallery_figure = go.Figure()
for order, line in enumerate(bands.T):
    gallery_figure.add_scatter(x=path, y=line, mode="lines+markers", name=f"Band {order + 1}")
gallery_figure.add_hrect(y0=bands[:, 0].max(), y1=bands[:, 1].min(), fillcolor="#ffbd50", opacity=0.24, line_width=0)
gallery_figure.add_scatter(x=path, y=path * 299792458 / (2 * period * 1.775) * 1e-12, line_dash="dot", name="Uniform n = 1.775")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Bloch phase / π", yaxis_title="Frequency (THz)", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Inspect the final mesh used in this experiment.

mesh_view = grid_figure(space=mesh)
mesh_view
