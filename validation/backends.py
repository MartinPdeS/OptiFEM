"""Time repeated solves independently of setup, including device synchronization."""

from time import perf_counter
import numpy as np
import OptiFEM as fem

devices = fem.available_backends()
for resolution in (8, 15, 24):
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(resolution,) * 3)
    matrix = mesh.assembly_plan().assemble(reaction=2)
    loads = np.random.default_rng(42).normal(size=(matrix.shape[0], 6))
    reference = matrix.factorize(method="ldlt").solve(rhs=loads)
    cases = [("cpu", workers) for workers in (1, 2, 4, 6)] + [(device, 1) for device in devices if device != "cpu"]
    for backend, workers in cases:
        precision = "mixed" if backend == "metal" else "float64"
        start = perf_counter()
        solver = matrix.factorize(method="cg", workers=workers, backend=backend, precision=precision)
        solver.solve(rhs=loads)
        cold = perf_counter() - start
        times = []
        for trial in range(3):
            start = perf_counter()
            fields = solver.solve(rhs=loads)
            times.append(perf_counter() - start)
            np.testing.assert_allclose(fields, reference, rtol=1e-8, atol=1e-7)
        print(f"{matrix.shape[0]:6d} nodes {backend:5s} {precision} workers={workers} cold={cold:.4f}s median={np.median(times):.4f}s residual={max(solver.relative_residuals):.2e}", flush=True)
