"""
Cool a three-dimensional slab
=============================

Apply a uniform inward surface heat flux and a convective boundary at the
opposite face. Verify the temperature at every tetrahedral degree of freedom.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/thermal_slab.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.box_mesh(size=(0.002, 0.001, 0.003), shape=(9, 5, 8), order=2)
heat = fem.ThermalSolver(mesh=mesh, conductivity=2)
heat.set_neumann(boundary="x_min", flux=2000)  # W/m²
heat.set_robin(boundary="x_max", coefficient=100, ambient=300)
result = heat.solve()
expected = 322 - 1000 * mesh.points[:, 0]
print("Maximum temperature error (K)", max(abs(result.temperature - expected)))
np.testing.assert_allclose(result.temperature, expected, rtol=0, atol=1e-8)
gallery_figure = result.plot()
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=mesh)
mesh_view
