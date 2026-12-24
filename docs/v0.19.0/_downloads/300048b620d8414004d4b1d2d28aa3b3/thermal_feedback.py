"""
Close an optical heating loop
=============================

Illuminate an absorbing cubic inclusion in a solid matrix. Compute
absorbed power, conduct it to the outer walls and let the solid expand
against a fixed bottom face. Thermal and volumetric strain shifts feed
back into scattering. The box is coarse to keep the example quick.
Check the energy balance before refining the optical grid and PML.

Repeat with zero expansion to separate the direct thermal shift from the strain contribution.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/thermal_feedback.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.box_mesh(size=[2e-6] * 3, shape=[7] * 3)
inside = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 0.27e-6
intensities = np.linspace(0, 4e9, 7)
gallery_figure = go.Figure()
for slope in (0, 5e-4, -5e-4):
    powers = []
    for irradiance in intensities:
        result = fem.solve_photothermal(mesh=mesh, wavelength=1e-6, pml_depth=2e-6 / 6, index=np.where(inside, 1.3 + 0.04j, 1), conductivity=1.5, irradiance=irradiance, thermo_optic=inside * slope, expansion=1.2e-5, strain_optic=-0.5 * inside if slope else 0, angular_order=6)
        absorbed = result.optical.absorption * irradiance
        np.testing.assert_allclose(-result.temperature.reactions.sum(), absorbed, atol=1e-12, rtol=1e-6)
        powers.append(result.optical.scattering * 1e12)
    print("Final defect history", result.defects)
    gallery_figure.add_scatter(x=intensities * 1e-9, y=powers, name=f"dn/dT = {slope:g} / K")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Irradiance (GW/m²)", yaxis_title="Scattering cross section (µm²)", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Inspect the final mesh used in this experiment.

mesh_view = grid_figure(space=mesh)
mesh_view
