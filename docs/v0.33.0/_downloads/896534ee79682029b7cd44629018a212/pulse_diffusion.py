"""
Watch two hot spots diffuse
===========================

Two short laser pulses have left a thin insulated film with a narrow
hot spot and a wider, cooler one. Which spot stays hottest after 20 ns?
Model only in-plane conduction after the pulses. All four edges have
zero heat flux. Temperature rise is measured relative to ambient.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/pulse_diffusion.png'

import numpy as np
import OptiFEM as fem
from OptiFEM.plotting import grid_figure, mesh_figure

mesh = fem.rectangle_mesh(size=(6e-6, 3e-6), shape=(72, 36))
x, y = mesh.points.T
conductivity = 10.0  # W/(m K)
capacity = 2e6  # J/(m³ K)
initial = 100 * np.exp(-((x - 1.6e-6) ** 2 + (y - 1.5e-6) ** 2) / (0.32e-6) ** 2)
initial += 60 * np.exp(-((x - 4.4e-6) ** 2 + (y - 1.5e-6) ** 2) / (0.7e-6) ** 2)

# %%
# Use Crank–Nicolson with 0.5 ns steps. The mass matrix integrates
# heat capacity over the film cross section. Its product with the
# temperature rise gives the stored energy per metre of thickness
# after summing over the nodes.

mass = capacity * mesh.mass()
problem = fem.PDEProblem(operator=conductivity * mesh.stiffness(), mass=mass)
energy = (mass @ initial).sum()
print("Initial energy (J/m)", energy)
for state in problem.integrate(initial=initial, times=np.linspace(0, 20e-9, 41), theta=0.5):
    np.testing.assert_allclose((mass @ state.values).sum(), energy, rtol=1e-10)

print("Left peak (K)", state.values[x < 3e-6].max())
print("Right peak (K)", state.values[x >= 3e-6].max())
assert x[initial.argmax()] < 3e-6 < x[state.values.argmax()]
gallery_figure = mesh_figure(space=mesh, values=state.values, label="Rise at 20 ns (K)", show_edges=False)
gallery_figure

# %%
# The narrow spot cools faster because of its steeper temperature
# gradients. Compare the initial field below. Read the colour scale
# on each figure separately as the peak drops.

before = mesh_figure(space=mesh, values=initial, label="Initial rise (K)", show_edges=False)
before

# %%
# Finite-element grid
# -------------------
#
# Energy conservation checks the insulated boundaries. For peak accuracy,
# halve the step size and then double the mesh resolution independently.

mesh_view = grid_figure(space=mesh)
mesh_view
