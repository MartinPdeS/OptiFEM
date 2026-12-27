"""Paired warm timings of LU and automatic scattering with equal residual targets."""

from time import perf_counter
import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=[2e-6] * 3, shape=[10] * 3)
inside = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 1e-6 / 3
settings = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=2e-6 / 3, permittivity=np.where(inside, (1.2 + 0.02j) ** 2, 1), angular_order=6, rtol=1e-8)
reference = fem.solve_scattering_3d(**settings, solver="direct")
for workers in (1, 2, 4):
    timings = {"direct": [], "auto": [], "matrix_free": []}
    for trial in range(6):
        methods = list(timings)
        for method in methods if trial % 2 else reversed(methods):
            start = perf_counter()
            result = fem.solve_scattering_3d(**settings, solver=method, workers=workers)
            elapsed = perf_counter() - start
            np.testing.assert_allclose(result.scattered, reference.scattered, rtol=1e-6, atol=2e-7)
            assert result.residual <= 1e-8
            if trial:
                timings[method].append(elapsed * 1000)
    for method, samples in timings.items():
        print(workers, method, "ms [25%, 50%, 75%]", np.percentile(samples, [25, 50, 75]), flush=True)
print("Available CG backends", fem.available_backends())
