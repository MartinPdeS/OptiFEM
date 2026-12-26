"""
Resolve a damped optical resonance
==================================

Combine a free-electron response with a single bound oscillator.
These illustrative parameters do not represent a measured metal.
Evaluate the complex relative permittivity separately at each wavelength
before passing it to a frequency-domain scattering solve.

Double the linewidth and compare the peak height with the inverse linewidth at resonance.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/metal_dispersion.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem

wavelength = np.linspace(400, 1050, 350) * 1e-9
resonance = 2 * np.pi * 299792458 / 620e-9
gallery_figure = go.Figure()
for width in (0.05, 0.15, 0.3):
    epsilon = fem.drude_lorentz(wavelength=wavelength, background=3, plasma=4e15, damping=1e14, oscillators=[(0.6, resonance, width * resonance)])
    assert np.all(epsilon.imag > 0)
    gallery_figure.add_scatter(x=wavelength * 1e9, y=epsilon.imag, name=f"γ / ω₀ = {width}")
gallery_figure.add_vline(x=620, line_dash="dot", line_color="#777")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Vacuum wavelength (nm)", yaxis_title="Imaginary permittivity", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure
