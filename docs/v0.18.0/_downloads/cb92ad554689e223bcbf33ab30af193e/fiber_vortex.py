"""
Reverse an optical vortex in a fiber
====================================

Combine two orthogonal LP11 fields with a quarter-cycle phase delay.
Change the sign of the delay to reverse the phase winding while the
bright ring stays in place. The calculation uses scalar weak guidance.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/fiber_vortex.png'

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

radius = 4.1e-6  # m
wavelength = 1064e-9  # m
cladding = 1.444
core = np.hypot(cladding, 0.14)
mesh = fem.fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=6, order=2)
inside = np.linalg.norm(mesh.points[mesh.cells[:, :3]], axis=2).max(axis=1) <= radius * (1 + 1e-12)
indices, modes = fem.solve_modes(space=mesh, wavelength=wavelength, refractive_index=np.where(inside, core, cladding), count=3)
assert np.all((indices > cladding) & (indices < core))
grid = np.linspace(-8e-6, 8e-6, 161)
first, second = [mesh.sample_grid(values=field, x=grid, y=grid) for field in modes[:, 1:].T]
vortex = first + 1j * second

# %%
# The solver may return either sign for each eigenvector. Measure the
# circulation along a counterclockwise square inside the core. Conjugate
# the field if needed so the first view always has charge +1.

square = vortex[60:101, 60:101]
loop = np.concatenate([square[0, :-1], square[:-1, -1], square[-1, :0:-1], square[:0:-1, 0]])
turns = np.angle(np.roll(loop, -1) * loop.conj()).sum() / (2 * np.pi)
np.testing.assert_allclose(abs(turns), 1, atol=1e-10)
if turns < 0:
    vortex = vortex.conj()
vortex /= vortex[80, 110] / abs(vortex[80, 110])
intensity = abs(vortex) ** 2 / np.max(abs(vortex) ** 2)
print("LP11 index splitting", abs(indices[1] - indices[2]))
print("Central intensity relative to the ring", intensity[80, 80])
assert intensity[80, 80] < 1e-4

# %%
# Add a tilted reference wave with a 2.4 µm fringe period to reveal the
# phase singularity. Follow the fork in the third panel when switching
# charge. The reference amplitude is half the peak vortex amplitude.
# The dotted circles mark the core boundary.

reference = 0.5 * np.exp(2j * np.pi * grid / 2.4e-6)
gallery_figure = make_subplots(rows=1, cols=3, subplot_titles=("Intensity", "Phase (rad)", "Interference"), horizontal_spacing=0.055)
gallery_figure.add_heatmap(x=grid * 1e6, y=grid * 1e6, z=intensity, colorscale="Inferno", showscale=False, hovertemplate="Relative intensity = %{z:.3f}<extra></extra>", row=1, col=1)
for charge, field in [(1, vortex), (-1, vortex.conj())]:
    phase = np.where(intensity > 0.005, np.angle(field), np.nan)
    fringes = abs(field / abs(field).max() + reference) ** 2 / 1.5**2
    gallery_figure.add_heatmap(x=grid * 1e6, y=grid * 1e6, z=phase, visible=charge == 1, zmin=-np.pi, zmax=np.pi, colorscale="Twilight", showscale=False, hovertemplate="Phase = %{z:.2f} rad<extra></extra>", row=1, col=2)
    gallery_figure.add_heatmap(x=grid * 1e6, y=grid * 1e6, z=fringes, visible=charge == 1, zmin=0, zmax=1, colorscale="Inferno", showscale=False, hovertemplate="Relative interference = %{z:.3f}<extra></extra>", row=1, col=3)
core_um = radius * 1e6
for column in [1, 2, 3]:
    gallery_figure.update_xaxes(showgrid=False, zeroline=False, title_text="x (µm)", constrain="domain", row=1, col=column)
    gallery_figure.update_yaxes(showgrid=False, zeroline=False, title_text="y (µm)" if column == 1 else None, showticklabels=column == 1, constrain="domain", scaleanchor="x" if column == 1 else f"x{column}", row=1, col=column)
    gallery_figure.add_shape(type="circle", x0=-core_um, x1=core_um, y0=-core_um, y1=core_um, line=dict(color="rgba(255,255,255,0.65)", width=1, dash="dot"), row=1, col=column)
buttons = [dict(label=label, method="update", args=[dict(visible=[True, positive, positive, not positive, not positive])]) for positive, label in [(True, "Charge +1"), (False, "Charge −1")]]
gallery_figure.update_layout(template="plotly_white", plot_bgcolor="#101126", margin=dict(l=55, r=15, t=88, b=52), updatemenus=[dict(type="buttons", direction="right", x=0.5, xanchor="center", y=1.14, yanchor="bottom", buttons=buttons)])
gallery_figure

# %%
# Phase is undefined at a zero of the field. The plot masks points below
# 0.5% of peak intensity. This is a transverse snapshot at the launch plane.

# %%
# Finite-element grid
# -------------------
#
# The triangles support the modes. The square pixel grid only samples their fields.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=mesh)
mesh_view
