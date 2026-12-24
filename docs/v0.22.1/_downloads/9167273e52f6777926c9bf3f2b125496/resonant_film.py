"""
Track absorption through a dispersive film
==========================================

A 100 nm film in vacuum contains a damped oscillator at 800 nm.
Follow the absorbed fraction across resonance. Compare the power lost
between two TEM ports with the exact normal-incidence slab result.
All coefficients here are illustrative.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/resonant_film.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

thickness = 100e-9
mesh = fem.box_mesh(size=(120e-9, 120e-9, 500e-9), shape=(4, 4, 51))
film = abs(mesh.points[mesh.cells, 2].mean(axis=1) - 250e-9) < thickness / 2
wavelengths = np.linspace(600, 1100, 31) * 1e-9
resonance = 2 * np.pi * 299792458 / 800e-9
parameters = dict(background=2.25, oscillators=[(0.25, resonance, 0.16 * resonance)])


def dielectric(wavelength):
    """Use vacuum in the leads at every wavelength in metres."""
    return np.where(film, fem.drude_lorentz(wavelength=wavelength, **parameters), 1)


results = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=wavelengths, permittivity=dielectric)
absorbed = np.array([1 - abs(r.s11) ** 2 - abs(r.s21) ** 2 for r in results])

# %%
# Sum all internal reflections using the complex propagation phase.
# The port reference planes change the phase of the amplitudes only.

index = np.sqrt(fem.drude_lorentz(wavelength=wavelengths, **parameters))
reflection = (1 - index) / (1 + index)
phase = np.exp(2j * np.pi * index * thickness / wavelengths)
denominator = 1 - (reflection * phase) ** 2
r = reflection * (1 - phase**2) / denominator
t = (1 - reflection**2) * phase / denominator
exact = 1 - abs(r) ** 2 - abs(t) ** 2
print("Maximum absolute absorption error", max(abs(absorbed - exact)))
np.testing.assert_allclose(absorbed, exact, atol=0.01, rtol=0)
gallery_figure = go.Figure()
gallery_figure.add_scatter(x=wavelengths * 1e9, y=exact, mode="lines", name="Exact slab", line=dict(color="#087e82", width=3))
gallery_figure.add_scatter(x=wavelengths * 1e9, y=absorbed, mode="markers", name="3D FEM", marker=dict(color="#dc5629", size=8, symbol="diamond-open"))
gallery_figure.update_layout(template="plotly_white", margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Vacuum wavelength (nm)", yaxis_title="Absorbed power", yaxis_tickformat=".0%", legend=dict(orientation="h", y=1.16))
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Ten axial intervals resolve the film. With 3, 4 and 5 nodes per
# transverse axis the maximum absorption error was 1.32, 0.59 and
# 0.34 percentage points. Refine the axial spacing separately.

mesh_view = grid_figure(space=mesh, horizontal=True)
mesh_view
