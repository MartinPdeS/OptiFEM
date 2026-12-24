"""Compare six native CPU workers to optional devices on 622,938 tetrahedra."""

from time import perf_counter
import numpy as np
import OptiFEM as fem

mesh = fem.box_mesh(size=(1, 1, 1), shape=(48, 48, 48))
matrix = mesh.assembly_plan().assemble(reaction=2)
exact = np.random.default_rng(42).standard_normal((matrix.shape[0], 6))
loads = matrix @ exact
print(f"{len(mesh.cells)} tetrahedra, {len(mesh.points)} nodes, six loads", flush=True)
for backend in fem.available_backends():
    precision = "mixed" if backend == "metal" else "float64"
    start = perf_counter()
    solver = matrix.factorize(method="cg", backend=backend, precision=precision, workers=6 if backend == "cpu" else 1, rtol=1e-10)
    times = []
    for repeat in range(4):
        if repeat:
            start = perf_counter()
        solution = solver.solve(rhs=loads)
        times.append(perf_counter() - start)
        error = np.linalg.norm(solution - exact) / np.linalg.norm(exact)
        if error > 1e-6 or max(solver.relative_residuals) > 1e-10:
            raise RuntimeError(f"Device failed reference check: {error}")
    print(backend, precision, "cold (s)", times[0], "warm quartiles (s)", np.percentile(times[1:], [25, 50, 75]), "error", error, flush=True)
