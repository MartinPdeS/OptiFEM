"""
Steer scattering with a nanoparticle array
==========================================

Nine glass beads form a square array in air. A 532 nm plane wave
illuminates the array along z with x polarization. Switch the pitch
to see interference reshape the angular scattering pattern.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/array_lobes.png'

import numpy as np
import plotly.graph_objects as go
from OptiFEM.laboratory import run_experiment

pitches = [150, 300, 500]  # nm
patterns = []
for spacing in pitches:
    report = run_experiment(study="ensemble", parameters=dict(radius=25, count=9, spacing=spacing))
    metrics = report["metrics"]
    print(spacing, "nm pitch, integrated and forward-field areas (nm²)", metrics)
    np.testing.assert_allclose(metrics["Scattered (nm²)"], metrics["Extinction (nm²)"], rtol=0.015)
    patterns.append(np.array(report["maps"]["Scattering (nm²/sr)"]))
azimuth, polar = np.meshgrid(np.linspace(0, 2 * np.pi, patterns[0].shape[1]), np.linspace(0, np.pi, patterns[0].shape[0]))

# %%
# Radius represents the square root of differential cross section.
# Color uses a shared absolute scale. Rotate the lobes to inspect the
# polarization null. One radiating dipole represents each bead.

gallery_figure = go.Figure()
buttons = []
for i, pattern in enumerate(patterns):
    radius = np.sqrt(pattern)
    gallery_figure.add_surface(
        x=radius * np.sin(polar) * np.cos(azimuth), y=radius * np.sin(polar) * np.sin(azimuth), z=radius * np.cos(polar), surfacecolor=pattern, colorscale="Plasma", colorbar_title="nm²/sr", cmin=0, cmax=np.max(patterns), visible=i == 2, hovertemplate="%{surfacecolor:.3f} nm²/sr<extra></extra>"
    )
    buttons.append(dict(label=f"{pitches[i]} nm", method="update", args=[{"visible": [i == j for j in range(3)]}]))
limit = np.sqrt(np.max(patterns))
axis = dict(range=[-limit, limit], showticklabels=False, title="")
gallery_figure.update_layout(scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="cube", camera=dict(eye=dict(x=0.95, y=1.12, z=0.5))), updatemenus=[dict(type="buttons", direction="right", active=2, x=0, xanchor="left", y=1.14, buttons=buttons)])
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=24, r=36, t=64, b=16))
gallery_figure

# %%
# Start at 500 nm, then reduce the pitch to 150 nm. Compare how much
# radiation reaches the equatorial plane at each spacing.
