"""
Look beneath a microscopic ring heater
======================================

Where does a ring of heat become a single hot spot? Inspect horizontal
slices through a glass substrate beneath a 1 mW annular heater. The
height and color of the surface both show temperature rise.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/ring_heater.png'

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

width = 40e-6  # m
thickness = 12e-6  # m
power = 1e-3  # W
bath = 300.0  # K
mesh = fem.box_mesh(size=(width, width, thickness), shape=(41, 41, 13))
centers = mesh.points[mesh.cells].mean(axis=1)
radius = np.linalg.norm(centers[:, :2] - width / 2, axis=1)
heater = (abs(radius - 8e-6) < 1.5e-6) & (centers[:, 2] > thickness - 1e-6)
density = power / mesh.measures[heater].sum()  # W/m³
substrate = fem.ThermalSolver(mesh=mesh, conductivity=1.4)  # W/(m K)
substrate.set_temperature(boundary="z_min", temperature=bath)
substrate.add_heat_source(power_density=heater * density)
result = substrate.solve()
rise = result.temperature - bath
print("Peak temperature rise (K)", rise.max())
print("Extracted heat (mW)", -result.reactions.sum() * 1e3)
np.testing.assert_allclose(-result.reactions.sum(), power, rtol=1e-7, atol=0)

# %%
# Select nodes by their coordinates so the plot does not depend on the
# numbering of the tetrahedra. All depths share one temperature scale.
# The shaded bands mark the heater footprint on the center line.
# Use the buttons to change the surface while keeping all profiles visible.

gallery_figure = make_subplots(rows=1, cols=2, specs=[[{"type": "surface"}, {"type": "xy"}]], column_widths=[0.55, 0.45], horizontal_spacing=0.1)
profiles = []
buttons = []
depths = [0, 3, 6, 9]  # µm
axis = (np.unique(mesh.points[:, 0]) - width / 2) * 1e6
for position, depth in enumerate(depths):
    layer = np.flatnonzero(np.isclose(mesh.points[:, 2], thickness - depth * 1e-6, atol=1e-12, rtol=0))
    x, y = mesh.points[layer, :2].T
    temperature = rise[layer[np.lexsort((x, y))]].reshape(len(axis), len(axis))
    print("Depth (µm)", depth, "center (K above bath)", temperature[20, 20], "maximum", temperature.max())
    profiles.append(temperature[len(axis) // 2])
    gallery_figure.add_surface(
        row=1,
        col=1,
        x=axis,
        y=axis,
        z=temperature,
        visible=position == 0,
        colorscale="Inferno",
        cmin=0,
        cmax=rise.max(),
        showscale=False,
        lighting=dict(ambient=0.86, diffuse=0.6, specular=0.08),
        hovertemplate="x = %{x:.1f} µm<br>y = %{y:.1f} µm<br>ΔT = %{z:.2f} K<extra></extra>",
    )
    buttons.append(dict(label="Surface" if depth == 0 else f"{depth} µm", method="restyle", args=[dict(visible=[value == depth for value in depths]), list(range(len(depths)))]))
for depth, profile, color, dash in zip(depths, profiles, ["#c03e19", "#c17a11", "#08748a", "#273d69"], ["solid", "dash", "dot", "dashdot"]):
    gallery_figure.add_scatter(x=axis, y=profile, name=f"{depth} µm", mode="lines", line=dict(width=2.8, color=color, dash=dash), row=1, col=2)
for center in [-8, 8]:
    gallery_figure.add_vrect(exclude_empty_subplots=False, x0=center - 1.5, x1=center + 1.5, fillcolor="#f5b954", opacity=0.18, line_width=0, row=1, col=2)
gallery_figure.update_xaxes(title_text="x at y = 0 (µm)", row=1, col=2)
gallery_figure.update_yaxes(title_text="Temperature rise (K)", rangemode="tozero", row=1, col=2)
gallery_figure.update_layout(
    template="plotly_white",
    annotations=[dict(text="40 × 40 µm · temperature rise", x=0.245, y=0, yshift=-36, xanchor="center", xref="paper", yref="paper", showarrow=False)],
    margin=dict(l=10, r=25, t=80, b=55),
    legend=dict(orientation="h", x=1, xanchor="right", y=1.06, yanchor="bottom"),
    scene=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False, range=[0, 1.05 * rise.max()]), camera=dict(eye=dict(x=0.96, y=-1.14, z=0.87)), aspectratio=dict(x=1, y=1, z=0.6), uirevision="heater"),
    updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1.06, yanchor="bottom", buttons=buttons)],
)
gallery_figure

# %%
# The bottom is held at 300 K and all other faces are insulating.
# The source is uniform in the selected cells. Energy balance checks the
# applied load. Refine the 1 µm spacing to resolve the heater edges before
# using the peak temperature for design.

# %%
# Finite-element grid
# -------------------
#
# The same volume mesh supplies every horizontal temperature slice.
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=mesh)
mesh_view
