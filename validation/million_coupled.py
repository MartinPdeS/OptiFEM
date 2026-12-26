"""Measure segregated DC and heating on the same million-tetrahedron mesh."""

import json
import sys
from importlib.util import find_spec
from time import perf_counter
import numpy as np
import OptiFEM as fem

start = perf_counter()
mesh = fem.box_mesh(size=[1.0, 0.5, 0.5], shape=[89, 45, 45])
created = perf_counter()
electric = fem.CurrentSolver(mesh=mesh, conductivity=2.0)
heat = fem.ThermalSolver(mesh=mesh, conductivity=1.0)
for name, v in (("x_min", 0.0), ("x_max", 1.0)):
    electric.set_voltage(boundary=name, voltage=v)
    heat.set_temperature(boundary=name, temperature=0.0)
current = electric.solve(backend="cpu", preconditioner="amg")
electrical = perf_counter()
heat.add_joule_heating(current=current)
result = heat.solve(backend="cpu", matrix_free=True)
finished = perf_counter()
x = mesh.points[:, 0]
temperature_error = np.max(np.abs(result.temperature - x * (1 - x)))
power = current.dissipated_power
assert len(mesh.cells) >= 1_000_000 and temperature_error < 1e-3
np.testing.assert_allclose([power, -result.reactions.sum()], [0.5, 0.5], rtol=1e-6)
peak = None
if find_spec("resource") is not None:
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
print(
    json.dumps(
        dict(
            peak_bytes=peak,
            cells=len(mesh.cells),
            nodes=len(x),
            mesh_s=created - start,
            dc_amg_s=electrical - created,
            heat_matrix_free_s=finished - electrical,
            power_W=power,
            removed_W=-result.reactions.sum(),
            max_temperature_error_K=temperature_error,
            dc_residual=current.residual,
            heat_residual=result.residual,
        )
    )
)
