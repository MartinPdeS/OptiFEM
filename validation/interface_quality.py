"""Measure geometry error, slivers and meshing time on offset circular interfaces."""

from time import perf_counter
import numpy as np
from OptiFEM import FunctionSpace, Waveguide, _native

# Coordinates in metres. The 3D membership bit describes the extended wall,
# which Studio clips to two prescribed end planes after meshing.
caps = [-0.31, 0.49]
sample = _native.Sample([2] * 3, [-1] * 3)
sample.add_footprint("core", [-0.42, -0.57, caps[0]], [0.58, 0.43, caps[1]], [])
section = Waveguide(size=(2, 2), background=1)
section.add_circle(name="core", radius=0.5, position=(0.08, -0.07), material=2)

print("dimension,intervals,passes,cells,minimum_quality,below_0.1,relative_geometry_error,seconds")
for dimension in (2, 3):
    for intervals in (32, 48, 64) if dimension == 2 else (8, 12, 16):
        for passes in (0, 2):
            start = perf_counter()
            if dimension == 2:
                fitted = section.mesh(resolution=intervals, fit_interfaces=True, quality_passes=passes)
                mesh = fitted.space
                inside = fitted.labels == 1
                exact = np.pi * 0.5**2
            else:
                native, masks = sample.mesh_memberships([2 / intervals] * 3, 50000, caps, workers=1, passes=passes)
                mesh = FunctionSpace._from_native(space=native)
                z = mesh.points[mesh.cells, 2]
                for cap in caps:
                    assert not np.any((z.min(axis=1) < cap - 1e-12) & (z.max(axis=1) > cap + 1e-12))
                inside = (np.asarray(masks) == 1) & (z.mean(axis=1) > caps[0]) & (z.mean(axis=1) < caps[1])
                exact = np.pi * 0.5**2 * (caps[1] - caps[0])
            elapsed = perf_counter() - start
            quality = mesh.cell_quality
            error = abs(mesh.measures[inside].sum() / exact - 1)
            print(dimension, intervals, passes, len(quality), quality.min(), np.count_nonzero(quality < 0.1), error, elapsed, sep=",")
