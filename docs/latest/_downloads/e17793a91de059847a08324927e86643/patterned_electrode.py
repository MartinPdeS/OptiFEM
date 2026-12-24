"""
Select a finite top electrode
=============================

Select exterior facets by their midpoints. The uncontacted top surface
is insulating. Inspect the fringing potential near the electrode edges.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/patterned_electrode.png'

import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(4e-6, 2e-6), shape=(40, 20))
top = mesh.face_indices(name="y_max")
centers = mesh.points[mesh.boundary_facets[top]].mean(axis=1)
electrode = top[abs(centers[:, 0] - 2e-6) < 0.6e-6]
solver = fem.ElectrostaticSolver(mesh=mesh, permittivity=4)
solver.set_voltage(boundary=electrode, voltage=5)
solver.set_voltage(boundary="y_min", voltage=0)
solution = solver.solve()
print("Potential range (V)", solution.potential.min(), solution.potential.max())
gallery_figure = solution.plot()
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
