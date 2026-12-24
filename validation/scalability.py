"""Reproducible CPU benchmarks. Run this file to emit a JSON report."""

import argparse
from importlib.util import find_spec
import json
import os
import platform
import subprocess
import sys
import sysconfig
from time import perf_counter
import numpy as np
import OptiFEM as fem
from OptiFEM import _native

if sys.platform in ("linux", "darwin"):
    import resource

cases = ("numpy_edges", "native_edges", "iterative", "matrix_free", "serial", "parallel", "full_update", "local_update")
if find_spec("scipy") is not None:
    cases += ("auxiliary",)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--points", type=int, default=7, help="Transverse grid points (default 7)")
parser.add_argument("--repeats", type=int, default=5)
parser.add_argument("--case", choices=cases, help=argparse.SUPPRESS)
args = parser.parse_args()
if args.points < 3 or args.repeats < 3:
    parser.error("Use at least three points and three timed samples.")
threads = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")}
if not args.case:
    rows = {}
    for case in cases:
        command = [sys.executable, __file__, "--case", case, "--points", str(args.points), "--repeats", str(args.repeats)]
        rows[case] = json.loads(subprocess.check_output(command, env={**os.environ, **threads}, text=True))
    if "auxiliary" in rows:
        np.testing.assert_allclose(rows["auxiliary"]["check"], rows["iterative"]["check"], rtol=1e-7, atol=1e-8)
    for left, right in zip(cases[::2], cases[1::2]):
        np.testing.assert_allclose(rows[left]["check"], rows[right]["check"], rtol=1e-7, atol=1e-8)
    print(
        json.dumps(
            dict(
                system=platform.platform(),
                cpu=platform.processor(),
                machine=platform.machine(),
                python=sys.version,
                compiler=sysconfig.get_config_var("CXX"),
                flags=sysconfig.get_config_var("CFLAGS"),
                numpy=np.__version__,
                optifem=fem.__version__,
                threads=threads,
                points=args.points,
                repeats=args.repeats,
                results=rows,
            ),
            indent=2,
        )
    )
    sys.exit()

n = args.points
mesh = fem.box_mesh(size=(0.2, 0.2, 1.0), shape=(n, n, 2 * n + 1))
cells = mesh.cells
waves = np.linspace(0.97, 1.03, 4)
if args.case.endswith("update"):
    points = mesh.points.copy()
    center = np.argmin(np.linalg.norm(points - [0.1, 0.1, 0.5], axis=1))
    points[center, 0] += 0.01 / n
    moved = fem.FunctionSpace(points=points, cells=cells)
    if args.case == "local_update":
        plan = fem.MaxwellGeometry(mesh=mesh)
times = []
for repeat in range(args.repeats + 1):
    start = perf_counter()
    if args.case == "numpy_edges":
        pairs = cells[:, np.stack(np.triu_indices(4, 1), axis=1)]
        edges, indices = np.unique(np.sort(pairs, axis=2).reshape(-1, 2), axis=0, return_inverse=True)
        indices = indices.reshape(-1, 6)
    elif args.case == "native_edges":
        edges, indices = _native.tetra_edges(cells)
    elif args.case in ("iterative", "matrix_free", "auxiliary"):
        solution = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, solver=args.case, restart=80, rtol=1e-10)
    elif args.case in ("serial", "parallel"):
        sweep = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=waves, solver="direct", jobs=2 if args.case == "parallel" else 1)
    else:
        current = moved if repeat % 2 == 0 else mesh
        if args.case == "local_update":
            plan.update(mesh=current)
        else:
            plan = fem.MaxwellGeometry(mesh=current)
    times.append(perf_counter() - start)
    if args.case.endswith("edges"):
        check = [len(edges), int(indices.sum()), int(indices[:, 0].sum())]
        del edges, indices
        if args.case == "numpy_edges":
            del pairs
    elif args.case in ("iterative", "matrix_free", "auxiliary"):
        check = [solution.s21.real, solution.s21.imag, float(np.linalg.norm(solution.electric))]
        if solution.residual > 1e-10:
            raise RuntimeError("Residual above target")
        del solution
    elif args.case in ("serial", "parallel"):
        check = [[result.s21.real, result.s21.imag, result.residual] for result in sweep]
        del sweep
    else:
        check = [float(np.linalg.norm(plan._mass)), float(np.linalg.norm(plan._curl))]
        if args.case == "full_update":
            del plan
peak = None
if sys.platform in ("linux", "darwin"):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
print(json.dumps(dict(tetrahedra=len(cells), cold_seconds=times[0], quartiles_seconds=np.percentile(times[1:], [25, 50, 75]).tolist(), peak_rss_mib=peak, check=check), allow_nan=False))
