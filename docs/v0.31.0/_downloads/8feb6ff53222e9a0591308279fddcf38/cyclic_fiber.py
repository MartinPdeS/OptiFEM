"""
Solve one sixth of a circular fiber
===================================

Select the positive helical HE11 class. Rotate the vector basis and
advance its phase by 60 degrees when interpreting adjacent sectors.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/cyclic_fiber.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

fiber = fem.geometries.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=np.hypot(1.444023621703261, 0.14), cladding=1.444023621703261, resolution=4)
wavelength = 1550e-9  # m
rotation = fem.Rotation(sectors=6, harmonic=1)
sector = fiber.solve(wavelength=wavelength, target_index=1.4475, order=2, rotation=rotation)
print("Index", sector.effective_indices[0])
print("Full effective area (µm²)", 6 * sector.effective_area[0] * 1e12)
assert abs(sector.effective_indices[0] - 1.447483007) < 3e-7
gallery_figure = sector.plot()
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# This is the sector used for the reduced calculation.
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=sector.space)
mesh_view
