"""
Steer a three-element optical antenna
=====================================

Phase the polarization of three y-directed sources a quarter wavelength
apart along x. The outgoing Fourier phase subtracts the source position
phase. An incoming phase gradient therefore steers the maximum toward
positive angles measured from z.

Double the emitter spacing and inspect the angular response for secondary maxima.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/dipole_array.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem

wavelength = 800e-9
positions = np.zeros((3, 3))
positions[:, 0] = np.arange(-1, 2) * wavelength / 4
angles = np.linspace(-90, 90, 361)
theta = np.deg2rad(angles)
rays = np.column_stack((np.sin(theta), np.zeros_like(theta), np.cos(theta)))
gallery_figure = go.Figure()
for steer in (-30, 0, 45):
    moments = np.zeros_like(positions, dtype=complex)
    moments[:, 1] = 1e-24 * np.exp(2j * np.pi * positions[:, 0] * np.sin(np.deg2rad(steer)) / wavelength)
    far = fem.polarization_far_field(locations=positions, moments=moments, directions=rays, wavelength=wavelength)
    intensity = np.sum(abs(far) ** 2, axis=1)
    assert angles[np.argmax(intensity)] == steer
    gallery_figure.add_scatter(x=angles, y=intensity / intensity.max(), name=f"{steer}°")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Observation angle (degrees)", yaxis_title="Normalized intensity", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure
