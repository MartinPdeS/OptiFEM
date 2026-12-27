"""One hundred manufactured loads for a screened Poisson equation on a rectangle."""

import json
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

if sys.platform in ("darwin", "linux"):
    import resource

results = []
for level in (32, 64, 128):
    start = perf_counter()
    mesh = fem.rectangle_mesh(size=(1.0, 0.8), shape=(level, level))
    x, y = mesh.points.T
    mass = mesh.mass()
    matrix = mesh.stiffness() + mass
    weights = mass @ np.ones(len(x))
    for boundary in ("DD", "DN", "ND", "NN"):
        # D pins both opposite sides along that axis. N has zero normal derivative.
        mask = np.zeros(len(x), bool)
        for axis, condition in zip((x, y), boundary):
            if condition == "D":
                mask |= (axis == axis.min()) | (axis == axis.max())
        solver = fem.ConstrainedSystem(matrix=matrix, dofs=np.flatnonzero(mask))
        modes = [(i, j) for i in range(1, 6) for j in range(1, 6)]
        exact = np.column_stack([(np.sin if boundary[0] == "D" else np.cos)(i * np.pi * x) * (np.sin if boundary[1] == "D" else np.cos)(j * np.pi * y / 0.8) for i, j in modes])
        source = exact * np.array([1 + np.pi**2 * (i * i + (j / 0.8) ** 2) for i, j in modes])
        solved = solver.solve(rhs=mass @ source)
        errors = np.sqrt((weights @ (solved.values - exact) ** 2) / (weights @ exact**2))
        for mode, error, residual in zip(modes, errors, solved.relative_residual):
            limit = 0.05 * (128 / level) ** 2
            results.append(dict(boundary=boundary, mode=mode, subdivisions=level, nodes=len(x), error=float(error), residual=float(residual), passed=bool(error <= limit and residual < 1e-8)))
    elapsed = perf_counter() - start
    peak = None
    if sys.platform in ("darwin", "linux"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    for row in results[-100:]:
        row.update(batch_seconds=elapsed, peak_bytes=peak)
for coarse, middle, fine in zip(results[:100], results[100:200], results[200:]):
    fine["order"] = float(np.log2(middle["error"] / fine["error"]))
    fine["passed"] &= fine["order"] >= 1.5 and coarse["error"] > middle["error"]
print(json.dumps(results, allow_nan=False))
sys.exit(int(not all(row["passed"] for row in results)))
