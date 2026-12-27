"""Measure the lossless TE10 vector mode on three rectangular PEC grids.

The 2 µm by 1 µm vacuum guide at 1550 nm has one propagating mode.
Compare the index to the cutoff formula and check the algebraic residual.
The largest grid has 100,000 triangles. Timings include assembly, sparse
factorization and mode extraction. Peak RSS covers the whole process.
"""

import json
import platform
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

if sys.platform in ("darwin", "linux"):
    import resource

width, height = 2e-6, 1e-6
wavelength = 1550e-9
exact = np.sqrt(1 - (wavelength / (2 * width)) ** 2)
rows = []
for divisions in (25, 50, 100):
    mesh = fem.rectangle_mesh(size=(width, height), shape=(5 * divisions, divisions))
    start = perf_counter()
    modes = fem.solve_vector_modes(space=mesh, refractive_index=1, wavelength=wavelength, target_index=0.9219, count=1, order=1, subspace_size=3, rtol=1e-8)
    elapsed = perf_counter() - start
    rows.append(dict(triangles=len(mesh.cells), unknowns=modes.system_size, seconds=elapsed, index=float(modes.effective_indices[0].real), error=float(abs(modes.effective_indices[0] - exact)), residual=float(modes.residuals[0])))
peak = None
if sys.platform in ("darwin", "linux"):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
print(json.dumps(dict(system=platform.platform(), engine=fem.__version__, python=platform.python_version(), peak_mib=peak, reference=exact, levels=rows), indent=2, allow_nan=False))
if rows[-1]["error"] > 1e-5 or any(row["residual"] > 1e-8 for row in rows) or any(row["error"] >= previous["error"] for previous, row in zip(rows, rows[1:])):
    raise RuntimeError("TE10 index convergence or residual check failed")
