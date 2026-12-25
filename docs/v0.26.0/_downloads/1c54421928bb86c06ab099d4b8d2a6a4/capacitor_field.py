"""
Resolve a dielectric interface
==============================

The normal displacement is continuous at the interface. The field in
the lower-permittivity layer is twice as large.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/capacitor_field.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(24, 12))
centers = mesh.points[mesh.cells].mean(axis=1)
relative = np.where(centers[:, 0] < 1e-6, 2.0, 4.0)
capacitor = fem.ElectrostaticSolver(mesh=mesh, permittivity=relative)
capacitor.set_voltage(boundary="x_min", voltage=3)
capacitor.set_voltage(boundary="x_max", voltage=0)
result = capacitor.solve()
charge = result.reactions[mesh.points[:, 0] == 0].sum()
print("Capacitance per length (F/m)", charge / 3)
np.testing.assert_allclose(result.electric_field[:, 0], 4e6 / relative, rtol=1e-10)
gallery_figure = result.plot(quantity="field")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
