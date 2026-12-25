"""Measure analytic error, solve time and fresh-process peak RSS for two model families."""

import json
import platform
import subprocess
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

if len(sys.argv) == 1:
    report = dict(platform=platform.platform(), cpu=platform.processor(), python=platform.python_version(), compiler=platform.python_compiler(), numpy=np.__version__, engine=fem.__version__, records=[])
    for problem, levels in [("Layered heat", (32, 64, 128)), ("Silicon TE0", (4, 8, 16))]:
        for level in levels:
            run = subprocess.run([sys.executable, __file__, problem, str(level)], capture_output=True, text=True)
            if run.returncode:
                raise RuntimeError(run.stderr)
            row = json.loads(run.stdout)
            previous = report["records"][-1] if report["records"] else None
            if previous and previous["problem"] == problem:
                row["order"] = float(np.log2(previous["error"] / row["error"]))
            report["records"].append(row)
    print(json.dumps(report, indent=2, allow_nan=False))
    if any(row["error"] > row["limit"] or row.get("order", 4) < (3.2 if row["problem"] == "Silicon TE0" else 1.9) for row in report["records"]):
        raise SystemExit("Accuracy or optical convergence threshold missed")
else:
    problem, n = sys.argv[1], int(sys.argv[2])
    if problem == "Layered heat":
        # Exact solution with sinusoidal transverse forcing and continuous interface flux.
        z = np.linspace(0, 1, n + 1)
        coefficients = np.where(z[:-1] < 0.5, 1.0, 10.0)
        exact = np.where(z <= 0.5, z * (1 - z), 0.25 - (z - 0.5) ** 2 / 10)
        sine = np.sin(np.pi * z)
        profile = sine[:, None, None] * sine[None, :, None]
        boundary = profile * exact
        conductivity = np.r_[coefficients[0], (coefficients[:-1] + coefficients[1:]) / 2, coefficients[-1]]
        source = profile * (2 + 2 * np.pi**2 * conductivity * exact)
        solver = fem.BoxPoisson(size=(1, 1, 1), shape=boundary.shape)
        start = perf_counter()
        field = solver.solve_layers(source=source, coefficients=coefficients, boundary=boundary)
        elapsed = perf_counter() - start
        error = max(float(abs(layer - target).max()) for layer, target in zip(field, boundary))
        limit = 0.001 * (32 / n) ** 1.9
        cells = solver.tetrahedra
        nodes = field.size
        unit = "K"
    else:
        # Even TE root with perfect electric walls at x = ±1.2 µm.
        vacuum = 2 * np.pi / 1.55
        left, right = 0.0, np.pi / 2
        for _ in range(60):
            phase = (left + right) / 2
            decay = np.sqrt((0.2 * vacuum) ** 2 * (3.48**2 - 1.44**2) - phase**2)
            if phase * np.tan(phase) < decay / np.tanh(5 * decay):
                left = phase
            else:
                right = phase
        reference = np.sqrt(3.48**2 - (phase / (0.2 * vacuum)) ** 2)
        mesh = fem.rectangle_mesh(size=(2.4e-6, 100e-9), shape=(12 * n, n // 2))
        distance = abs(mesh.points[mesh.cells, 0].mean(axis=1) - 1.2e-6)
        indices = np.where(distance < 200e-9, 3.48, 1.44)
        start = perf_counter()
        modes = fem.solve_vector_modes(space=mesh, refractive_index=indices, wavelength=1.55e-6, order=2, target_index=3.2, rtol=1e-10)
        elapsed = perf_counter() - start
        error = float(abs(modes.effective_indices[0] - reference))
        limit = 1e-4 * (4 / n) ** 3.2
        cells = len(mesh.cells)
        nodes = len(mesh.points)
        unit = "index"
    peak = None
    if sys.platform in ("darwin", "linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    print(json.dumps(dict(problem=problem, level=n, elements=cells, nodes=nodes, error=error, unit=unit, limit=limit, seconds=elapsed, peak_mib=peak), allow_nan=False))
