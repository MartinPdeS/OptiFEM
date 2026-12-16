"""
Inspect coupled silicon rails
=============================

Switch between the two supermodes and view the signed transverse
field. Estimate the first complete transfer length for identical rails.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/coupler_modes.png'

import OptiFEM as fem

guide = fem.geometries.DirectionalCoupler(width=0.5e-6, height=0.22e-6, gap=0.2e-6, core=3.48, background=1.44, size=(2.8e-6, 1.62e-6), resolution=30)
modes = guide.solve(wavelength=1550e-9, target_index=2.5, count=2, order=2)
print("Effective indices", modes.effective_indices)
print("Transfer length (µm)", modes.coupling_length * 1e6)
gallery_figure = modes.plot(component="Ex", part="real")
gallery_figure
