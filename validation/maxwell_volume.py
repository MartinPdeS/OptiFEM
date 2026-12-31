"""Measure edge assembly and matrix-free products in a fresh Unix process per trial."""

import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
import OptiFEM as fem

if len(sys.argv) == 1:
    runs = []
    for trial in range(5):
        child = subprocess.run([sys.executable, Path(__file__), str(trial)], capture_output=True, check=True, text=True)
        runs.append(json.loads(child.stdout))
    print(json.dumps(dict(platform=platform.platform(), version=fem.__version__, runs=runs), indent=2))
else:
    import resource

    mesh = fem.box_mesh(size=(1, 1, 1), shape=(20, 18, 16))
    start = perf_counter()
    volume = fem.MaxwellVolume(mesh=mesh, permittivity=2.25)
    assembled = perf_counter()
    values = np.sin(np.arange(volume.size))
    for _ in range(10):
        product = volume.apply(values=values, wavelength=0.55)
    elapsed = perf_counter() - assembled
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    norm = float(np.linalg.norm(product))
    np.testing.assert_allclose(norm, 12336.10054642743, rtol=1e-11)
    print(json.dumps(dict(tetrahedra=len(mesh.cells), unknowns=volume.size, assembly_seconds=assembled - start, product_seconds=elapsed / 10, process_peak_bytes=peak, product_norm=norm)))
