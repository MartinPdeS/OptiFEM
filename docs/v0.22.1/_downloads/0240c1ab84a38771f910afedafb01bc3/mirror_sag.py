"""
Bend a micromirror with voltage
===============================

A clamped silicon mirror spans a circular electrode. Predict the
reflected phase error under a 40 V bias. The 100 µm radius plate has
a 2.5 µm gap and a 2 µm thickness.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/mirror_sag.png'

import numpy as np
import plotly.graph_objects as go
from OptiFEM.laboratory import run_experiment

report = run_experiment(study="mirror", parameters=dict(voltage=40, gap=2.5, thickness=2))
sag = np.array(report["maps"]["Deflection (nm)"])
phase = np.array(report["maps"]["Reflected phase at 633 nm (rad)"])
axis = np.linspace(-100, 100, len(sag))  # µm
x, y = np.meshgrid(axis, axis)
outside = x * x + y * y > 100**2
print("Linear and nonlinear center displacements (nm)", report["metrics"])
np.testing.assert_allclose(phase, 4 * np.pi * sag / 633)
np.testing.assert_allclose(report["values"][-1], report["values"][-2], rtol=0.001)
assert report["metrics"]["Sag (nm)"] > report["metrics"]["Linear (nm)"]

# %%
# Downward displacement is exaggerated. Color encodes the magnitude
# of the round-trip phase shift at 633 nm. Halve the voltage and compare
# with the quadratic pressure law. This single-mode plate calculation
# neglects residual stress and dynamic pull-in.

gallery_figure = go.Figure(go.Surface(x=axis, y=axis, z=np.where(outside, np.nan, -sag), surfacecolor=phase, colorscale="Plasma", colorbar_title="Phase (rad)", contours_z=dict(show=True, usecolormap=True, project_z=True), hovertemplate="x %{x} µm · y %{y} µm<br>z %{z:.2f} nm<extra></extra>"))
gallery_figure.update_layout(scene=dict(xaxis_title="x (µm)", yaxis_title="y (µm)", zaxis=dict(title="z (nm)", nticks=4), aspectratio=dict(x=1, y=1, z=0.45), camera=dict(eye=dict(x=1.05, y=1.2, z=0.85))))
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=15, r=25, t=5, b=20))
gallery_figure

# %%
# At 40 V the center moves about 15.9 nm, producing about 0.32 rad
# of reflected phase shift relative to the rim.
