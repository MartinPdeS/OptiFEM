"""Render the computed LP01 intensity with the finite element grid on one side."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import fiber_mesh, solve_modes

radius = 4.1e-6
mesh = fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=8, order=2)
nodes = mesh.cells[:, :3]
core = np.linalg.norm(mesh.points, axis=1)[nodes].max(axis=1) <= radius * (1 + 1e-12)
index = np.where(core, np.hypot(1.444023621703261, 0.14), 1.444023621703261)
indices, fields = solve_modes(space=mesh, wavelength=1550e-9, refractive_index=index)
axis = np.linspace(-12, 12, 650) * 1e-6
intensity = mesh.sample_grid(values=fields[:, 0], x=axis, y=axis) ** 2
intensity /= np.nanmax(intensity)

# %%
figure, ax = plt.subplots(figsize=(6, 6))
figure.subplots_adjust(0, 0, 1, 1)
ax.set(xlim=(-12, 12), ylim=(-12, 12), aspect="equal")
ax.axis("off")
disk = plt.Circle((0, 0), 11.7, transform=ax.transData)
image = ax.imshow(intensity, origin="lower", extent=(-12, 12, -12, 12), cmap="magma", vmin=0, vmax=1)
image.set_clip_path(disk)
lines = ax.triplot(*mesh.points.T * 1e6, nodes, color="#79e8e2", lw=0.48, alpha=0.72)
half = plt.Polygon(
    [(0, 0), *[(11.7 * np.cos(a), 11.7 * np.sin(a)) for a in np.linspace(0.22, np.pi + 0.22, 361)]],
    transform=ax.transData,
)
for line in lines:
    line.set_clip_path(half)
ax.add_patch(plt.Circle((0, 0), radius * 1e6, fill=False, color="white", lw=1, linestyle=(0, (4, 4)), alpha=0.86))
figure.savefig(Path(__file__).parent / "source" / "_static" / "mode.png", dpi=160, transparent=True)
plt.close(figure)
