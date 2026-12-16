"""
Reverse the electro-optic bias
==============================

A uniform dielectric in a conducting guide isolates the yy response to
an x-directed field. Compare the signed index change with the TE10 formula.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/pockels_sweep.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem

tensor = np.zeros((6, 3))
tensor[1, 0] = 30e-12  # m/V
medium = fem.MultiphysicsMaterial(optical=1.5, electrical=fem.ElectricalProperties(relative_permittivity=3, pockels=tensor))
width = 2e-6  # m
wavelength = 1550e-9  # m
section = fem.Waveguide(size=(width, 1e-6), background=medium, resolution=10).mesh()
voltages = np.linspace(-5, 5, 11)
indices = []
for voltage in voltages:
    electrode = fem.ElectrostaticSolver(mesh=section)
    electrode.set_voltage(boundary="x_min", voltage=voltage)
    electrode.set_voltage(boundary="x_max", voltage=0)
    mode = section.solve(wavelength=wavelength, target_index=1.45, order=2, electric_field=electrode.solve())
    indices.append(mode.effective_indices[0].real)
expected = np.sqrt(1 / (1 / 1.5**2 + tensor[1, 0] * voltages / width) - (wavelength / (2 * width)) ** 2)
print("Maximum index error", max(abs(indices - expected)))
gallery_figure = go.Figure(go.Scatter(x=voltages, y=expected - expected[5], name="Analytical", mode="lines"))
gallery_figure.add_scatter(x=voltages, y=np.array(indices) - indices[5], name="Coupled FEM", mode="markers", marker_size=9)
gallery_figure.update_layout(template="plotly_white", xaxis_title="Applied voltage (V)", yaxis_title="Effective index change")
gallery_figure
