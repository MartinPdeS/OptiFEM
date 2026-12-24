"""
Localize light inside a Bragg nanocavity
========================================

Sandwich a half-wave defect between two identical four-pair mirrors.
Look inside a transmission peak to see how a transparent resonator can
store a large field. This one-dimensional model assumes normal incidence.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/defect_light.png'

import numpy as np
import plotly.graph_objects as go
from OptiFEM.laboratory import run_experiment

pairs = 4
report = run_experiment(study="cavity", parameters=dict(pairs=pairs, index=2.1, wavelength=1550))
energy = np.array(report["maps"]["Field enhancement |E/Eᵢ|²"])
wavelengths = np.linspace(1450, 1650, len(energy))  # nm
interfaces = np.arange(energy.shape[1])
print("Integrated transmission (nm) by spectral resolution", list(zip(report["levels"], report["values"])))
np.testing.assert_allclose(report["metrics"]["Transmission (%)"], 100, atol=1e-9)
np.testing.assert_allclose(report["values"][-1], report["values"][-2], rtol=1e-4)

# %%
# The two dotted lines bound the central defect. Interface number
# counts layers with different physical thicknesses. Increase the pair
# count and check spectral convergence as the resonance narrows.

gallery_figure = go.Figure(go.Heatmap(x=interfaces, y=wavelengths, z=energy, colorscale="Inferno", colorbar_title="|E/Eᵢ|²", hovertemplate="Interface %{x}<br>%{y:.2f} nm<br>%{z:.2f} ×<extra></extra>"))
for boundary in (2 * pairs, 2 * pairs + 1):
    gallery_figure.add_vline(x=boundary, line_dash="dot", line_color="white")
gallery_figure.update_layout(xaxis_title="Interface number", yaxis_title="Wavelength (nm)")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure
