"""Measure implicit box solves in fresh processes with analytical checks."""

import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import OptiFEM as fem

if len(sys.argv) == 1:
    records = []
    for intervals in (32, 64, 80, 120):
        result = subprocess.run([sys.executable, Path(__file__), str(intervals)], capture_output=True, check=True, text=True)
        records.append(json.loads(result.stdout))
    print(json.dumps(records, indent=2))
else:
    import resource

    n = int(sys.argv[1])
    solver = fem.BoxPoisson(size=(1, 1, 1), shape=(n + 1,) * 3)
    sine = np.sin(np.linspace(0, np.pi, n + 1))
    exact = sine[:, None, None] * sine[None, :, None] * sine
    source = 6 * np.pi**2 * exact
    start = perf_counter()
    field = solver.solve(source=source, coefficient=2)
    seconds = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    error = float(np.max(abs(field - exact)))
    assert error < 0.84 / n**2
    print(json.dumps(dict(version=fem.__version__, platform=platform.platform(), solver="BoxPoisson", implicit_tetrahedra=solver.tetrahedra, unknowns=(n - 1) ** 3, seconds=seconds, process_peak_bytes=peak, peak_K=float(field.max()), max_error_K=error)))
