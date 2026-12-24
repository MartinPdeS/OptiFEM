"""Measure end-to-end 3D Maxwell wall time and process high-water memory."""

import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

if sys.platform in ("darwin", "linux"):
    import resource

mesh = fem.box_mesh(size=[2e-6] * 3, shape=[7] * 3)
inside = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 1e-6 / 3
print("Median of three solves with one worker. Peak RSS is cumulative for this process.")
for solver in ("direct", "iterative", "fgmres"):
    elapsed = []
    for repeat in range(3):
        start = perf_counter()
        result = fem.solve_scattering_3d(mesh=mesh, wavelength=1.5e-6, pml_depth=2e-6 / 3, permittivity=np.where(inside, (1.2 + 0.02j) ** 2, 1), angular_order=6, solver=solver, workers=1)
        elapsed.append(perf_counter() - start)
    print(f"{solver}: {result.unknowns} unknowns, {result.iterations} steps, residual {result.residual:.3g}, scattering {result.scattering:.9g} m², median {np.median(elapsed):.4f} s")
    if solver == "direct":
        reference = result.scattered
    else:
        np.testing.assert_allclose(result.scattered, reference, rtol=1e-6, atol=2e-7)
    if sys.platform in ("darwin", "linux"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
        print(f"Peak RSS {peak:.1f} MiB")
