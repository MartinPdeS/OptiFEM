"""
Find the hot spot in a resistive neck
=====================================

A thin conductor joins two wide pads. Current crowds into the neck,
but the hottest point also depends on the path to the heat sinks.
Compare two solutions at the same voltage. The second updates
resistivity from the local temperature after each solve.

The 2D section represents a device uniform through its thickness.
Power is per metre of thickness. The weakly conducting surroundings
carry a small leakage current and conduct heat.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/self_heating.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.feedback import electrothermal
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(4e-6, 2e-6), shape=(48, 24))
x, y = mesh.points[mesh.cells].mean(axis=1).T
metal = (abs(x - 2e-6) > 0.5e-6) | (abs(y - 1e-6) < 0.25e-6)
dc = fem.CurrentSolver(mesh=mesh, conductivity=np.where(metal, 250.0, 0.001))  # S/m
heat = fem.ThermalSolver(mesh=mesh, conductivity=np.where(metal, 5.0, 1.4))  # W/(m K)
dc.set_voltage(boundary="x_min", voltage=3)
dc.set_voltage(boundary="x_max", voltage=0)
for side in ("x_min", "x_max"):
    heat.set_temperature(boundary=side, temperature=293.15)

# %%
# Compare dissipation and check that all electrical power leaves the pads.
# Only the conductor has a temperature coefficient, in inverse kelvin.

baseline = dc.solve()
pair = electrothermal(electrical=dc, thermal=heat, resistivity_slope=np.where(metal, 0.0039, 0.0))
print("Fixed resistivity (W/m)", baseline.dissipated_power)
print("With feedback (W/m)", pair.current.dissipated_power)
print("Peak temperature (K)", pair.temperature.temperature.max())
print("Final temperature defect (K)", pair.defects[-1])
assert pair.current.dissipated_power < baseline.dissipated_power
np.testing.assert_allclose(-pair.temperature.reactions.sum(), pair.current.dissipated_power, rtol=1e-6)
gallery_figure = pair.temperature.plot()
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The neck boundaries coincide with grid lines. Double both interval
# counts to check the peak temperature before interpreting it.

mesh_view = grid_figure(space=mesh)
mesh_view
