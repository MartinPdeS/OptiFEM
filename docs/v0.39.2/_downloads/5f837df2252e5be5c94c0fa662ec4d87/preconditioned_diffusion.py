"""
Compare preconditioners for diffusion
======================================

Solve one fixed quadratic mesh using conjugate gradients (CG) with three
different choices of preconditioner. The direct solve provides a reference
for the discrete system. The solver checks each illumination separately.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/preconditioned_diffusion.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import DiffusionSolver, box_mesh
from OptiFEM.plotting import grid_figure, mesh_figure

mesh = box_mesh(size=(2e-3, 2e-3, 4e-3), shape=(7, 7, 13), order=2)
diffusion = 1 / 3060  # m
absorption = 20  # 1/m
leakage = np.zeros(len(mesh.boundary_facets))
source = np.zeros((len(leakage), 2))  # W/m²
for column, face in enumerate(("z_min", "z_max")):
    facets = mesh.face_indices(name=face)
    leakage[facets] = 0.5
    source[facets, column] = 500

reference = DiffusionSolver(space=mesh, diffusion=diffusion, absorption=absorption, leakage=leakage)
direct = reference.solve(boundary_source=source)
print(f"{len(mesh.points):,} unknowns per illumination")

# %%
# Each solver prepares its preconditioner once for both columns.
# The tolerance controls the linear algebra error on this fixed mesh.
methods = ("none", "jacobi", "incomplete_cholesky")
iterations = []
for method in methods:
    solver = DiffusionSolver(
        space=mesh,
        diffusion=diffusion,
        absorption=absorption,
        leakage=leakage,
        method="cg",
        preconditioner=method,
        rtol=1e-10,
        max_iterations=500,
    )
    field = solver.solve(boundary_source=source)
    np.testing.assert_allclose(field, direct, rtol=1e-8)
    iterations.append(solver.iterations)
    print(f"{method}   iterations {solver.iterations}   largest relative residual {max(solver.relative_residuals):.2e}")

# %%
# Compare iteration counts on the same operator. Incomplete Cholesky
# requires extra setup and triangular solves, so time a complete scan
# before choosing a method for larger meshes.
figure, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
positions = np.arange(len(methods))
for column, color, label in [
    (0, "#116878", "Illumination at z = 0"),
    (1, "#d26a35", "Illumination at z = 4 mm"),
]:
    bars = ax.barh(
        positions + (column - 0.5) * 0.34,
        np.asarray(iterations)[:, column],
        height=0.31,
        color=color,
        label=label,
    )
    ax.bar_label(bars, padding=4)
ax.set_yticks(positions, ["No preconditioner", "Jacobi", "Incomplete Cholesky"])
ax.set(xlabel="CG iterations", title="Convergence at a relative tolerance of 10⁻¹⁰")
ax.set_xlim(0, 1.16 * np.max(iterations))
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False, fontsize=9)
plt.show()

# %%
# The direct solution below uses illumination at the far end of the slab.
gallery_figure = mesh_figure(show_edges=False, space=mesh, values=direct[:, 1], label="Fluence rate (W/m²)", colorscale="Viridis", horizontal=True)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=mesh, horizontal=True)
mesh_view
