"""
Watch a bead relax into an optical trap
=======================================

Release a 40 nm radius polystyrene bead 330 nm from the center of a
Gaussian beam in water. How does laser power change the return time?
This transverse Rayleigh model includes Stokes drag and omits Brownian
motion and axial scattering.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/bead_capture.png'

import numpy as np
import plotly.graph_objects as go
from OptiFEM.laboratory import run_experiment

powers = [30, 60, 120]  # mW
trajectories = []
for power in powers:
    report = run_experiment(study="trap", parameters=dict(power=power, radius=40, waist=0.55))
    exact = report["metrics"]["Exact (pN/µm)"]
    np.testing.assert_allclose(report["values"][-1], exact, rtol=0.001)
    path = report["trajectory"]
    trajectories.append(path)
    print(power, "mW, stiffness (pN/µm)", exact, "time to 100 nm (ms)", np.interp(0.1, path["x"][::-1], path["time_ms"][::-1]))
np.testing.assert_allclose(trajectories[0]["time_ms"], 4 * np.array(trajectories[-1]["time_ms"]))

# %%
# All releases start at 0.6 beam waists. Doubling the power doubles
# stiffness and halves the mechanical relaxation time. Compare the times
# where each curve crosses the dotted capture threshold.

gallery_figure = go.Figure()
for power, path in zip(powers, trajectories):
    gallery_figure.add_scatter(x=path["time_ms"], y=np.array(path["x"]) * 1000, name=f"{power} mW", mode="lines", line_width=3)
gallery_figure.add_hline(y=100, line_dash="dot", annotation_text="100 nm")
gallery_figure.update_layout(xaxis_title="Time after release (ms)", yaxis_title="Distance from focus (nm)")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure
