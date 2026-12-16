"""Measure setup and repeated solves separately on a fixed physical domain."""

import json
import platform
from time import perf_counter
import numpy as np
import OptiFEM as fem

records = []
for count in (9, 13, 17):
    mesh = fem.box_mesh(size=(4e-3,) * 3, shape=(count,) * 3)
    coefficients = dict(diffusion=3e-4, reaction=20, boundary=0.5)
    plan = mesh.assembly_plan()
    matrix = plan.assemble(**coefficients)
    loads = np.random.default_rng(42).standard_normal(len(mesh.points))
    reference = matrix.solve(rhs=loads)
    for method in ("lu", "ldlt", "jacobi", "amg", "matrix_free"):
        timings = []
        for trial in range(6):
            start = perf_counter()
            if method == "matrix_free":
                solver = mesh.matrix_free(**coefficients)
            elif method in ("jacobi", "amg"):
                solver = matrix.factorize(method="cg", preconditioner=method)
            else:
                solver = matrix.factorize(method=method)
            prepared = perf_counter()
            result = solver.solve(rhs=loads)
            elapsed = perf_counter() - prepared
            if trial:
                timings.append([prepared - start, elapsed])
            residual = np.linalg.norm(matrix @ result - loads) / np.linalg.norm(loads)
            if residual > 1e-9 or np.linalg.norm(result - reference) > 1e-8 * np.linalg.norm(reference):
                raise RuntimeError(f"Failed accuracy check for {method} at {count} nodes per axis")
            del solver
        quartiles = np.percentile(timings, [25, 50, 75], axis=0)
        records.append(
            dict(method=method, nodes=len(mesh.points), cells=len(mesh.cells), element_bytes=mesh.element_bytes, assembled_bytes=matrix.storage_bytes, plan_bytes=plan.storage_bytes, relative_residual=float(residual), setup_seconds=quartiles[:, 0].tolist(), solve_seconds=quartiles[:, 1].tolist())
        )
print(json.dumps(dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__, optifem=fem.__version__, percentiles=[25, 50, 75], records=records), indent=2, allow_nan=False))
