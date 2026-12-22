"""
Check a mirror-reduced polarization
===================================

An electric mirror normal to x permits Ex. A magnetic mirror normal to
y selects the complementary parity. Compare the full and reduced areas.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/fiber_parity.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

fiber = fem.geometries.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=np.hypot(1.444023621703261, 0.14), cladding=1.444023621703261, resolution=4)
wavelength = 1550e-9  # m
settings = dict(wavelength=wavelength, target_index=1.4475, order=2)
full = fiber.solve(**settings)
quarter = fiber.solve(**settings, symmetry_x="electric", symmetry_y="magnetic")
print("Triangles", len(full.space.cells), len(quarter.space.cells))
np.testing.assert_allclose(full.effective_area, 4 * quarter.effective_area, atol=0, rtol=2e-4)
gallery_figure = quarter.plot(component="Ex")
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# The quarter domain uses the two symmetry boundaries.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=quarter.space)
mesh_view
