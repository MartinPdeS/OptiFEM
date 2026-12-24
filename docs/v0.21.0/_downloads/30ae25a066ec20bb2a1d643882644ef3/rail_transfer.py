"""
Watch light cross between silicon waveguides
============================================

Two parallel rails can exchange light without touching. Launch a coherent
mixture of their two guided supermodes and follow it over one beat length.
Select a launch side to reverse the transfer.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/rail_transfer.png'

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1550e-9  # m
guide = fem.geometries.DirectionalCoupler(width=500e-9, height=220e-9, gap=200e-9, core=3.48, background=1.44, size=(2.8e-6, 1.62e-6), resolution=30)
modes = guide.solve(wavelength=wavelength, target_index=2.5, count=2, order=2).normalized(power=1e-3)
distance = np.linspace(0, 2 * modes.coupling_length, 161)
phase = 2 * np.pi * (modes.effective_indices[1] - modes.effective_indices[0]).real * distance / wavelength
print("First transfer length (µm)", modes.coupling_length * 1e6)

# %%
# Integrate the electric intensity over the vertical direction using
# triangle centroids. A 35 nm Gaussian display width makes irregularly
# spaced centroids comparable. Choose the relative launch phase that
# maximizes the integrated intensity on the left half of the device.

centers = modes.space.points[modes.space.cells[:, :3]].mean(axis=1)
horizontal_min, horizontal_max = modes.space.points[:, 0].min(), modes.space.points[:, 0].max()
horizontal = centers[:, 0] - (horizontal_max + horizontal_min) / 2
first, second = modes.electric.transpose(2, 0, 1)
background = np.sum(abs(first) ** 2 + abs(second) ** 2, axis=1) / 2
overlap = np.sum(first.conj() * second, axis=1)
area = modes.space.measures
left = horizontal < 0
overlap *= np.exp(-1j * np.angle(area[left] @ overlap[left]))
axis = np.linspace(-950e-9, 950e-9, 121)
projection = area * np.exp(-0.5 * ((axis[:, None] - horizontal) / 35e-9) ** 2)
mean = (projection @ background)[:, None]
fringes = np.real((projection @ overlap)[:, None] * np.exp(1j * phase))
intensity = mean + fringes
print("Left rail contrast", np.max(intensity[axis < 0, 0]) / np.max(intensity[axis > 0, 0]))
np.testing.assert_allclose(intensity[:, 0], intensity[:, -1], rtol=1e-10)
assert intensity[axis < 0, 0].max() > intensity[axis > 0, 0].max()
middle = len(distance) // 2
assert intensity[axis < 0, middle].max() < intensity[axis > 0, middle].max()

# %%
# Integrate the unsmoothed intensity on each side of the center line.
# The dashed boundaries mark the silicon rails. The curves show fractions
# of the electric intensity integrated over the cross section.

gallery_figure = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.68, 0.32], vertical_spacing=0.07)
buttons = []
peak = max(intensity.max(), (mean - fringes).max())
for side, sign in enumerate([1, -1]):
    gallery_figure.add_heatmap(
        x=distance * 1e6,
        y=axis * 1e6,
        z=(mean + sign * fringes) / peak,
        zmin=0,
        zmax=1,
        colorscale="Inferno",
        visible=side == 0,
        colorbar=dict(title="|E|² / peak", thickness=11, len=0.69, y=0.68, tickvals=[0, 0.5, 1]),
        hovertemplate="z = %{x:.2f} µm<br>x = %{y:.2f} µm<br>Relative intensity = %{z:.2f}<extra></extra>",
        row=1,
        col=1,
    )
    fractions = []
    for mask in [left, ~left]:
        integral = area[mask] @ background[mask] + sign * np.real((area[mask] @ overlap[mask]) * np.exp(1j * phase))
        fractions.append(integral)
    for fraction, label, color, dash in zip(fractions, ["Left", "Right"], ["#096d82", "#cb5224"], ["solid", "dash"]):
        gallery_figure.add_scatter(x=distance * 1e6, y=fraction / sum(fractions), mode="lines", name=label, visible=side == 0, line=dict(color=color, width=2.6, dash=dash), hovertemplate=label + " %{y:.1%}<extra></extra>", row=2, col=1)
    buttons.append(dict(label=["Launch left", "Launch right"][side], method="update", args=[dict(visible=[index // 3 == side for index in range(6)])]))
for edge in [-0.6, -0.1, 0.1, 0.6]:
    gallery_figure.add_hline(y=edge, row=1, col=1, line_color="rgba(255,255,255,0.52)", line_dash="dash", line_width=1)
gallery_figure.add_vline(x=modes.coupling_length * 1e6, line_color="#8496ac", line_dash="dot", line_width=1)
gallery_figure.update_yaxes(title_text="x (µm)", row=1, col=1)
gallery_figure.update_yaxes(title_text="Share", tickformat=".0%", tickvals=[0, 0.5, 1], range=[-0.04, 1.04], row=2, col=1)
gallery_figure.update_xaxes(title_text="Propagation distance z (µm)", row=2, col=1)
gallery_figure.update_layout(template="plotly_white", margin=dict(l=64, r=20, t=55, b=55), legend=dict(orientation="h", x=1, xanchor="right", y=1.03, yanchor="bottom"), updatemenus=[dict(type="buttons", direction="right", x=0, xanchor="left", y=1, yanchor="bottom", pad=dict(b=9), buttons=buttons)])
gallery_figure

# %%
# The dotted line marks half a beat length. This two-mode reconstruction
# assumes identical, uniform, lossless rails and neglects radiation at the
# input. The color shows projected electric intensity, not modal power.

# %%
# Finite-element grid
# -------------------
#
# Only the transverse cross section is meshed. Propagation uses the two mode phases.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=modes.space)
mesh_view
