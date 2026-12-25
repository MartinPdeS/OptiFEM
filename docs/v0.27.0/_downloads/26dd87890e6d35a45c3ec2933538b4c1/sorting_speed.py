"""
Choose a flow speed for acoustic sorting
========================================

A standing acoustic wave drives beads toward the center of a
100 µm channel. The large beads arrive first. At very low flow speeds
the small beads catch up. Find the best sampled speed for each pair.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/sorting_speed.png'

import numpy as np
import plotly.graph_objects as go
from OptiFEM.laboratory import run_experiment

speeds = np.arange(5, 31, 1)  # mm/s
radii = [2, 3, 4]  # µm, compared with a 1 µm reference
separations = []
for radius in radii:
    distances = []
    for speed in speeds:
        report = run_experiment(study="separator", parameters=dict(radius=radius, speed=int(speed), energy=2))
        separation = report["metrics"]["Separation (µm)"]
        np.testing.assert_allclose(separation, report["metrics"]["Exact (µm)"], atol=3e-5)
        distances.append(separation)
    print(radius, "µm bead, best sampled speed (mm/s)", speeds[np.argmax(distances)])
    separations.append(distances)

# %%
# Mark the largest outlet separation on each curve. A maximum at a
# range endpoint only bounds the optimum. The midpoint trajectory solver
# is checked against the exact migration law at each flow speed.
# The plug-flow model neglects diffusion and particle interactions.

gallery_figure = go.Figure()
for radius, distances, color in zip(radii, separations, ["#087e82", "#dc5629", "#574baf"]):
    peak = np.argmax(distances)
    gallery_figure.add_scatter(x=speeds, y=distances, name=f"{radius} µm vs 1 µm", mode="lines", line=dict(width=3, color=color))
    gallery_figure.add_scatter(x=[speeds[peak]], y=[distances[peak]], mode="markers", marker=dict(size=11, color=color, symbol="diamond"), showlegend=False)
gallery_figure.update_layout(xaxis_title="Flow speed (mm/s)", yaxis_title="Outlet separation (µm)", hovermode="x unified")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure
