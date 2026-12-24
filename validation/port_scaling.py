"""Compare full and port-only 3D TEM scans in fresh Unix processes."""

import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

if len(sys.argv) == 1:
    records = []
    for mode in ("full", "ports"):
        child = subprocess.run([sys.executable, Path(__file__), mode], text=True, check=True, capture_output=True)
        records.append(json.loads(child.stdout))
    np.testing.assert_allclose(records[0]["amplitudes"], records[1]["amplitudes"], atol=1e-10, rtol=0)
    print(json.dumps(records, indent=2))
else:
    import resource

    mesh = fem.box_mesh(size=(0.24e-6, 0.2e-6, 1e-6), shape=(5, 5, 21))
    wavelengths = np.linspace(1.45e-6, 1.65e-6, 48)
    start = perf_counter()
    results = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=wavelengths, ports_only=sys.argv[1] == "ports", solver="direct")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    print(json.dumps(dict(mode=sys.argv[1], seconds=perf_counter() - start, peak_bytes=peak, cells=len(mesh.cells), unknowns=results[0].unknowns, max_residual=max(r.residual for r in results), amplitudes=[[r.s11.real, r.s11.imag, r.s21.real, r.s21.imag] for r in results])))
