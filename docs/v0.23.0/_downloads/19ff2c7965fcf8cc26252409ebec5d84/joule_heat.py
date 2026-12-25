"""
Heat a resistor with a DC voltage
=================================

Drive a uniform strip across its width. Transfer its electrical power to
the heat equation and compare the temperature with a parabolic solution.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/joule_heat.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(20, 10)).quadratic()
resistor = fem.CurrentSolver(mesh=mesh, conductivity=4)  # S/m
resistor.set_voltage(boundary="x_min", voltage=5)
resistor.set_voltage(boundary="x_max", voltage=0)
current = resistor.solve()
print("Electrical power (W/m)", current.dissipated_power)
heat = fem.ThermalSolver(mesh=mesh, conductivity=2)  # W/(m K)
heat.set_temperature(boundary="y_min", temperature=300)
heat.add_joule_heating(current=current)
result = heat.solve()
print("Sink power (W/m)", -result.reactions.sum())
np.testing.assert_allclose(result.temperature.max(), 306.25, rtol=0, atol=1e-8)
gallery_figure = result.plot()
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
