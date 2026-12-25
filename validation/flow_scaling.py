"""Measure four uniform duct solves in a fresh process. Peak RSS includes imports."""

import json
from statistics import median
import sys
from time import perf_counter
import OptiFEM as fem

try:
    import resource
except ImportError:
    resource = None

mesh = fem.box_mesh(size=(300e-6, 100e-6, 60e-6), shape=(27, 9, 5))
times = []
for _ in range(4):
    start = perf_counter()
    result = fem.focused_flow(mesh=mesh, sample_rate=2e-12, sheath_rates=(2e-12, 2e-12), relaxation=1.0)
    times.append(perf_counter() - start)
peak = None
if resource and sys.platform in ("darwin", "linux"):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
print(json.dumps(dict(tetrahedra=len(mesh.cells), seconds=times, median_seconds=median(times), peak_rss_mib=peak, pressure_pa=list(result["pressures"]))))
