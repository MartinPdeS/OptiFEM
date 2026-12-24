"""
Check three analytical solutions
================================

A small residual alone cannot establish spatial accuracy. Compare pressure
in a rigid duct and magnetic flux in a current sheet on three meshes.
The clamped bar then checks the scale and sign of displacement.

All lengths below are in metres. The acoustic drive is 1 Pa at x = 0.
The wall at x = 1 reflects the wave. The infinite current sheet has unit
thickness, uniform axial current and zero vector potential on both faces.
"""

from time import perf_counter
import matplotlib.pyplot as plt
import numpy as np
import OptiFEM as fem

speed = 340.0  # m/s
frequency = 50.0  # Hz
wavenumber = 2 * np.pi * frequency / speed
permeability = 4 * np.pi * 1e-7  # H/m
current = 1e6  # A/m²
intervals = [6, 12, 24]
pressure_errors = []
flux_errors = []
figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
for count in intervals:
    start = perf_counter()
    duct = fem.box_mesh(size=(1, 0.1, 0.1), shape=(count + 1, 3, 3))
    pressure = fem.acoustic_pressure(space=duct, frequency=frequency, speed=speed, drive="x_min")
    x = duct.points[:, 0]
    reference = np.cos(wavenumber * (1 - x)) / np.cos(wavenumber)
    pressure_errors.append(np.linalg.norm(pressure - reference) / np.linalg.norm(reference))
    slab = fem.rectangle_mesh(size=(1, 1), shape=(count + 1, count + 1))
    potential, flux = fem.magnetostatic_2d(space=slab, permeability=permeability, current_density=current, grounded=["x_min", "x_max"])
    position = slab.points[slab.cells, 0].mean(axis=1) - slab.points[:, 0].mean()
    target = permeability * current * position
    flux_errors.append(np.linalg.norm(flux[:, 1] - target) / np.linalg.norm(target))
    storage = sum(mesh.points.nbytes + mesh.cells.nbytes for mesh in (duct, slab))
    print(f"{count} intervals, {len(duct.cells)} tetrahedra, {len(slab.cells)} triangles, {storage / 1024:.1f} KiB mesh arrays, {perf_counter() - start:.3f} s")
    print(f"Relative errors in pressure {pressure_errors[-1]:.3g} and flux {flux_errors[-1]:.3g}")

axes[0].plot(x[np.argsort(x)], reference[np.argsort(x)], color="#1a4161", label="Standing wave")
axes[0].scatter(x, pressure.real, s=8, color="#d96429", label="FEM")
axes[0].set(xlabel="Distance (m)", ylabel="Pressure (Pa)", title="Closed duct")
axes[1].plot(position, target, color="#1a4161", label="Ampère law")
axes[1].scatter(position, flux[:, 1], s=5, color="#138678", label="FEM")
axes[1].set(xlabel="Offset (m)", ylabel="Magnetic flux density (T)", title="Current sheet")
for series, label, color in ((pressure_errors, "Pressure", "#d96429"), (flux_errors, "Flux density", "#138678")):
    axes[2].loglog(intervals, series, "o-", label=label, color=color)
axes[2].set(xlabel="Intervals", ylabel="Relative sample error", title="Mesh convergence", xticks=intervals, xticklabels=intervals)
for axis in axes:
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
plt.show()

# %%
# Flux uses spatial derivatives of a piecewise linear potential. Its error
# falls more slowly than the pressure error. These are sample norms for
# these geometries, not bounds on other observables.
#
# For the tensile test, zero Poisson ratio permits uniform extension
# even with a fully fixed end face. The expected tip shift is force per
# area times length divided by Young modulus.

length = 0.01
traction = 1e6  # Pa
young = 70e9  # Pa
bar = fem.box_mesh(size=(length, 0.001, 0.001), shape=(13, 4, 4), grading=(1, 1, 1.5))
solid = fem.ElasticSolid(space=bar, young=young, poisson=0, clamp="x_min")
solution = solid.solve(tractions={"x_max": [traction, 0, 0]})
tip = solution.displacement[:, 0].max()
print(f"Computed extension {tip * 1e9:.4f} nm, reference {traction * length / young * 1e9:.4f} nm")
