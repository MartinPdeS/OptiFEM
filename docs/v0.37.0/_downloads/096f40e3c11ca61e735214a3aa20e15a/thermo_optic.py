"""
Tune a strip with a heat source
===============================

Assign thermal data to the core and cladding. Compute the optical response
on the same mesh using illustrative material coefficients.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/thermo_optic.png'

import OptiFEM as fem
from OptiFEM.plotting import grid_figure

core = fem.MultiphysicsMaterial(optical=3.48, thermal=fem.ThermalProperties(conductivity=5, thermo_optic_coefficient=1.8e-4))
cladding = fem.MultiphysicsMaterial(optical=1.44, thermal=fem.ThermalProperties(conductivity=1.4, thermo_optic_coefficient=1e-5))
section = fem.geometries.StripWaveguide(width=0.5e-6, height=0.22e-6, size=(2.1e-6, 1.62e-6), core=core, background=cladding, resolution=22).mesh()
heat = fem.ThermalSolver(mesh=section)
heat.set_temperature(boundary="y_min", temperature=293.15)
heat.add_heat_source(region="strip", power_density=1e14)
temperature = heat.solve()
settings = dict(wavelength=1550e-9, target_index=2.5, order=2)
cold = section.solve(**settings)
heated = section.solve(temperature=temperature, **settings)
print("Peak temperature (K)", temperature.temperature.max())
print("Effective index change", (heated.effective_indices - cold.effective_indices).real)
gallery_figure = temperature.plot()
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=section.space)
mesh_view
