"""
Design a conductive path to a cold wall
=======================================

Two heaters share a 6 mm by 4 mm substrate. The left edge is held at
ambient temperature. Keep the mean conductor fraction at 35 percent and
minimize the temperature rise weighted by heater power.
"""

import matplotlib.pyplot as plt
import numpy as np
import OptiFEM as fem

mesh = fem.rectangle_mesh(size=(0.006, 0.004), shape=(48, 32))
x, y = mesh.points[mesh.cells].mean(axis=1).T
heaters = (x > 0.005) & (abs(abs(y - 0.002) - 0.001) < 0.0003)
load = mesh.integral_weights(coefficient=heaters.astype(float) * 1e7)  # W/m
design = fem.thermal_topology(space=mesh, load=load, sink="x_min", conductivity=(1, 40), fraction=0.35, iterations=30)
print(f"Mean heated-region rise from {design.history[0] / load.sum():.3f} to {design.history[-1] / load.sum():.3f} K")
figure, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
coordinates = mesh.points.T * 1e3
for axis, title, values, cmap in zip(axes, ["Conductor fraction", "Temperature rise (K)"], [design.density, design.temperature[mesh.cells].mean(axis=1)], ["viridis", "inferno"]):
    plot = axis.tripcolor(*coordinates, mesh.cells, facecolors=values, cmap=cmap)
    axis.set(title=title, xlabel="x (mm)", ylabel="y (mm)", aspect="equal")
    figure.colorbar(plot, ax=axis, orientation="horizontal", shrink=0.8)
axes[2].plot(design.history / load.sum(), color="#087c86", linewidth=2)
axes[2].set(xlabel="Accepted updates", ylabel="Weighted rise (K)", title="Thermal objective")
axes[2].grid(alpha=0.25)
plt.show()

# %%
# Intermediate fractions represent a conductivity interpolation. No length
# scale limits the smallest feature. Repeat on a finer mesh and re-solve
# any manufactured binary layout before comparing its performance.
