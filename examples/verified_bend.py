"""Follow a silicon strip through a bend and check numerical sensitivity."""

import numpy as np
from OptiFEM.geometries import StripWaveguide

wavelength = 1550e-9  # m
radii = np.array([20, 10, 5]) * 1e-6  # m at the box center
guide = StripWaveguide(width=500e-9, height=220e-9, core=3.48, size=(4e-6, 3.6e-6), resolution=36)
settings = dict(wavelength=wavelength, target_index=2.45, order=2, pml_thickness=600e-9)
results = guide.sweep_bending_radius(radii=radii, workers=2, minimum_overlap=0.9, **settings)
for radius, modes in zip(radii, results):
    print(f"Radius {radius * 1e6:.1f} µm, n_eff {modes.effective_indices[0]:.7g}, overlap {modes.tracking_confidence[0]:.4f}")

# A failed check means the corresponding observable needs more investigation.
verification = guide.verify(bend_radius=radii[-1], resolutions=[24, 36, 48], index_tolerance=0.005, loss_tolerance=1.0, **settings)
print(verification.report())
