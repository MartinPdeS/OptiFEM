"""
Reuse a mesh while changing absorption
======================================

A scattering slab becomes more absorbing during a scan. Keep the same
source, connectivity and symbolic ordering throughout the scan.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/repeated_systems.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

depth = 8e-3  # m
space = fem.box_mesh(size=(2e-3, 2e-3, depth), shape=(5, 5, 33))
plan = space.assembly_plan(workers=2)
diffusion = 3e-4  # m
absorption = [5, 20, 80]  # 1/m
facets = space.points[space.boundary_facets].mean(axis=1)
input_face = (facets[:, 2] == 0).astype(float)
load = space.boundary_mass(coefficient=input_face) @ np.ones(len(space.points))  # 1 W/m²

# %%
# Use reflecting walls and nonzero absorption. Each new absorption
# changes the numerical factors. Reusing the old factors would give
# exactly the same profile at every step.
x, y, z = space.points.T
line = np.flatnonzero((x == 1e-3) & (y == 1e-3))
line = line[np.argsort(z[line])]
gallery_figure = go.Figure()
for step, rate in enumerate(absorption):
    matrix = plan.assemble(diffusion=diffusion, reaction=rate)
    if step == 0:
        solver = matrix.factorize(method="ldlt")
    else:
        solver.refactor(matrix=matrix)
    fluence = solver.solve(rhs=load)
    np.testing.assert_allclose(matrix @ fluence, load, atol=1e-17)
    gallery_figure.add_scatter(x=z[line] * 1e3, y=fluence[line], name=f"{rate} m⁻¹", mode="lines+markers")
    print(f"{rate} m⁻¹   exit fluence rate {fluence[line[-1]]:.3f} W/m²")
gallery_figure.update_layout(template="plotly_white", colorway=["#106b80", "#d15123", "#5641a4"], margin=dict(l=80, r=30, t=55, b=60), legend=dict(orientation="h", y=1.15), xaxis_title="Depth (mm)", yaxis_title="Fluence rate (W/m²)", legend_title="Absorption")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=space, horizontal=True)
mesh_view
