"""
Convert guided modes with an offset insert
==========================================

A 1.2 µm wide conducting channel carries two propagating modes at a
vacuum wavelength of 1 µm. Launch the first mode from the left. A
dielectric insert breaks mirror symmetry and couples power into the
second mode. Move it to the centre to suppress conversion.

Reverse the offset and compare the phase of the second transmitted channel using the same port basis.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/mode_converter.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(33, 19))
x, y = mesh.points[mesh.cells].mean(axis=1).T
for offset in (0, 0.2e-6):
    insert = (abs(x - 1e-6) < 0.25e-6) & (abs(y - 0.6e-6 - offset) < 0.2e-6)
    device = fem.PlanarMaxwell(mesh=mesh, permittivity=np.where(insert, 1.4**2, 1))
    ports = device.ports(wavelength=1e-6)
    power = abs(ports.scattering[:, 0]) ** 2
    print("Offset (µm)", offset * 1e6, "R1, R2, T1, T2", power)
    np.testing.assert_allclose(power.sum(), 1, atol=1e-10)
    np.testing.assert_allclose(ports.scattering, ports.scattering.T, atol=1e-10)

# %%
# Display the signed instantaneous longitudinal field with the first
# incident channel carrying 1 W/m. A closed power balance checks the
# port normalization. Refine both directions to check the conversion.

# On this grid the offset raises the second transmitted channel from
# about 0.08% to 25.6% of incident power. The small centred signal
# measures residual discretization asymmetry. Sample the P1 field
# inside each triangle for a continuous view.

horizontal = np.linspace(0, 2, 401)
vertical = np.linspace(0, 1.2, 241)
field = mesh.sample_grid(values=ports.fields[:, 0].real / 1e3, x=horizontal * 1e-6, y=vertical * 1e-6)
gallery_figure = go.Figure(go.Heatmap(x=horizontal, y=vertical, z=field, zmid=0, colorscale="RdBu", colorbar_title="kV/m"))
gallery_figure.add_shape(type="rect", x0=0.75, x1=1.25, y0=0.6, y1=1, line=dict(width=2, color="#f7ad38"))
gallery_figure.update_layout(template="plotly_white", margin=dict(l=65, r=25, t=25, b=55), xaxis_title="Propagation (µm)", yaxis_title="Height (µm)")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The insert follows element edges. The ports are the left and right ends.

mesh_view = grid_figure(space=mesh)
mesh_view
