"""Measure setup, warm solves and process memory in separate processes.

Run with BLAS and OpenMP thread counts set to one. The manufactured
right-hand side isolates iteration error from mesh approximation error.
"""

import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import numpy as np
import OptiFEM as fem


if len(sys.argv) == 1:
    records = []
    for n in (64, 128, 256):
        for coarse in (0, 1):
            output = subprocess.run([sys.executable, Path(__file__), str(n), str(coarse)], capture_output=True, check=True, text=True)
            records.append(json.loads(output.stdout))
    print(json.dumps(records, indent=2))
else:
    n = int(sys.argv[1])
    coarse = bool(int(sys.argv[2]))
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(n, n))
    x, y = mesh.points.T
    start = perf_counter()
    matrix = mesh.stiffness() + mesh.mass()
    assembly = perf_counter() - start
    exact = np.sin(5 * x) + y
    load = matrix @ exact
    labels = np.minimum((x * 8).astype(int), 7) + np.minimum((y * 8).astype(int), 7) * 8
    start = perf_counter()
    solver = fem.SchwarzSolver(matrix=matrix, partitions=labels, coarse=coarse)
    setup = perf_counter() - start
    times = []
    for _ in range(3):
        start = perf_counter()
        values, history = solver.solve(rhs=load, rtol=1e-9)
        times.append(perf_counter() - start)
    error = float(np.max(abs(values - exact)))
    if history[-1] > 1e-9 or error > 1e-7:
        raise RuntimeError("Manufactured solution failed")
    peak = None
    if sys.platform in ("darwin", "linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    # Same operator, two independent loads and two linear combinations.
    targets = np.column_stack((exact, x * y, exact + x * y, 2 * exact - x * y))
    loads = np.column_stack([matrix @ target for target in targets.T])
    start = perf_counter()
    batch, histories = solver.solve(rhs=loads, rtol=1e-9)
    batch_seconds = perf_counter() - start
    batch_error = float(np.max(abs(batch - targets)))
    if any(h[-1] > 1e-9 for h in histories) or not batch_error <= 1e-7:
        raise RuntimeError("Recycled loads failed")
    print(
        json.dumps(
            dict(
                assembly_s=assembly,
                solve_samples_s=times,
                batch_s=batch_seconds,
                batch_iterations=[len(h) - 1 for h in histories],
                batch_error=batch_error,
                platform=platform.platform(),
                engine=fem.__version__,
                intervals=n,
                nodes=len(x),
                coarse=coarse,
                setup_s=setup,
                iterations=len(history) - 1,
                median_s=float(np.median(times)),
                peak_process_bytes=peak,
                residual=history[-1],
                error=error,
            )
        )
    )
