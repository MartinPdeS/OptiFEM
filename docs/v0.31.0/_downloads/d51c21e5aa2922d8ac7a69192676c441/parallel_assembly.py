"""
Time parallel stiffness assembly
================================

Measure matrix assembly on a fixed quadratic mesh. The node coordinates
and element data are ready before the timer starts. Worker counts are
upper limits. The fastest choice depends on the mesh and hardware.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/parallel_assembly.png'

from time import perf_counter
import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import box_mesh
from OptiFEM.plotting import grid_figure

space = box_mesh(size=(4e-3, 4e-3, 4e-3), shape=(14, 14, 14), order=2)
diffusion = 1 / 3060  # m
probe = np.cos(space.points[:, 2] / 1e-3)
reference = space.stiffness(coefficient=diffusion) @ probe
times = {1: [], 2: [], 4: []}

# %%
# Alternate the order to reduce timing bias. Check each matrix on the
# same field outside the timed interval, without forming a dense matrix.
for trial in range(6):
    for workers in reversed(times) if trial % 2 else times:
        start = perf_counter()
        matrix = space.stiffness(coefficient=diffusion, workers=workers)
        times[workers].append(1e3 * (perf_counter() - start))
        np.testing.assert_array_equal(matrix @ probe, reference)
        del matrix

medians = [np.median(samples) for samples in times.values()]
figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
bars = axis.bar([str(count) for count in times], medians, color="#116878", width=0.6)
axis.bar_label(bars, fmt="%.2f", padding=3)
axis.set_ylim(0, max(medians) * 1.2)
axis.set(
    xlabel="Requested workers",
    ylabel="Median assembly time (ms)",
    title=f"Quadratic stiffness on {len(probe):,} nodes",
)
plt.show()

# %%
# The mesh stays fixed for every timing run. The surface shows the boundary triangles.
# Choose Cutaway to expose the faces of the interior tetrahedra.
gallery_figure = grid_figure(space=space)
gallery_figure
