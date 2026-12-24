"""
Cool a pair of chip hot spots
=============================

Two heaters share a 4 mm by 2 mm conducting sheet. How much does a
stronger substrate sink reduce their temperature? Reuse one multigrid
hierarchy while the distributed cooling coefficient changes.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/cooling_map.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

seed = fem.rectangle_mesh(size=(4e-3, 2e-3), shape=(12, 6))
sheet_conductance = 0.002  # W/K
hierarchy = fem.GeometricMultigrid(coarse=seed, levels=4, diffusion=sheet_conductance, reaction=5000)
mesh = hierarchy.space
x, y = mesh.points[mesh.cells].mean(axis=1).T * 1e3  # mm
power_density = 2e6 * sum(np.exp(-((x - center) ** 2 + (y - 1) ** 2) / 0.08) for center in (1.3, 2.7))
load = mesh.integral_weights(coefficient=power_density)
horizontal = np.linspace(0, 4e-3, 201)
vertical = np.linspace(0, 2e-3, 101)
fields = []
temperature = None
cooling = [2500, 5000, 10000]
for sink in cooling:
    operator = mesh.matrix_free(diffusion=sheet_conductance, reaction=sink)
    temperature = hierarchy.solve(rhs=load, operator=operator, initial=temperature)
    np.testing.assert_allclose(sink * (mesh.integral_weights() @ temperature), load.sum(), rtol=1e-7)
    print(sink, "W/(m² K)", hierarchy.iterations, "iterations, peak rise (K)", temperature.max())
    fields.append(mesh.sample_grid(values=temperature, x=horizontal, y=vertical))

# %%
# Switch the cooling strength with the buttons. The fixed color range
# reveals how much the peaks fall. Insulated edges force the substrate
# to carry all generated heat. The integrated sink checks this balance.

gallery_figure = go.Figure()
buttons = []
for index, sink in enumerate(cooling):
    gallery_figure.add_heatmap(x=horizontal * 1e3, y=vertical * 1e3, z=fields[index], zmin=0, zmax=np.max(fields), colorscale="Inferno", visible=index == 0, colorbar_title="ΔT (K)")
    buttons.append(dict(label=f"{sink} W/(m² K)", method="update", args=[{"visible": [j == index for j in range(len(cooling))]}]))
gallery_figure.update_layout(xaxis_title="Position (mm)", yaxis=dict(title="Height (mm)", scaleanchor="x"), updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1.22, buttons=buttons)])
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=mesh)
mesh_view
