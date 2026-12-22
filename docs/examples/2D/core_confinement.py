"""
Track how light leaves the core
================================

Sweep the vacuum wavelength while holding both material indices fixed.
Integrating the squared scalar field over the core gives a confinement
fraction. This is a scalar intensity measure, without vector corrections.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/core_confinement.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import fiber_mesh, solve_modes
from OptiFEM.plotting import grid_figure, mode_figure

radius = 4.1e-6  # m
cladding = 1.444
core = np.hypot(cladding, 0.14)
wavelengths = np.linspace(1.0, 1.8, 9) * 1e-6  # m
space = fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=6, order=2)
radii = np.linalg.norm(space.points, axis=1)
inside = radii[space.cells[:, :3]].max(axis=1) <= radius * (1 + 1e-12)
index = np.where(inside, core, cladding)
core_mass = space.mass(coefficient=inside.astype(float))
mass = space.mass()

# %%
# Weighting the mass matrix by the core mask integrates over whole
# triangles and accounts for nodes shared across the interface.
fractions = []
for wavelength in wavelengths:
    indices, modes = solve_modes(space=space, wavelength=wavelength, refractive_index=index)
    assert cladding < indices[0] < core
    field = modes[:, 0]
    fractions.append((field @ (core_mass @ field)) / (field @ (mass @ field)))
assert 0 < fractions[-1] < fractions[0] < 1

# %%
# The field spreads into the cladding at longer wavelengths.
figure, axis = plt.subplots(figsize=(7, 4), layout="constrained")
axis.plot(wavelengths * 1e9, np.array(fractions) * 100, "o-", color="#106e77", linewidth=2)
axis.set(xlabel="Vacuum wavelength (nm)", ylabel="Core intensity fraction (%)", title="Fundamental mode confinement")
axis.grid(alpha=0.2)
plt.show()

# %%
# The intensity is peak-normalized at the longest wavelength. The dashed circle marks the core.
gallery_figure = mode_figure(space=space, field=field, radius=radius)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=space)
mesh_view
