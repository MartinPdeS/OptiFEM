"""Perforated copper busbar under fixed voltage with isothermal end terminals.

Run in a fresh process with the CAD extra. Lengths in mm in the history,
SI after meshing. RSS includes meshing and previous grids in the process.
"""

import json
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

if sys.platform in ("linux", "darwin"):
    import resource

features = [dict(name="blank", op="box", origin=[0, 0, 0], size=[60, 16, 2])]
previous = "blank"
for i, x in enumerate((8, 22, 38, 52)):
    tool = f"tool{i}"
    name = f"cut{i}"
    features.extend([dict(name=tool, op="cylinder", origin=[x, 8, -1], vector=[0, 0, 4], radius=3), dict(name=name, op="difference", inputs=[previous, tool])])
    previous = name
rows = []
for spacing in (1.8, 1.1, 0.7):
    start = perf_counter()
    with fem.CAD(unit=1e-3) as cad:
        regions, _ = cad.replay(features=features, faces={"drive": (previous, "-x"), "return": (previous, "+x")})
        mesh = cad.mesh(regions=regions, spacing=spacing, curvature=24, workers=1)
    meshed = perf_counter()
    dc = fem.CurrentSolver(mesh=mesh, conductivity=5.8e7)
    heat = fem.ThermalSolver(mesh=mesh, conductivity=400)
    for face, voltage in [("x_min", 0.01), ("x_max", 0.0)]:
        dc.set_voltage(boundary=face, voltage=voltage)
        heat.set_temperature(boundary=face, temperature=300)
    bias = dc.solve(matrix_free=True)
    heat.add_heat_source(power_density=bias.joule_heating)
    solution = heat.solve(matrix_free=True)
    end = perf_counter()
    power = bias.dissipated_power
    removed = -solution.reactions.sum()
    volume = (60 * 16 - 4 * np.pi * 3**2) * 2e-9
    np.testing.assert_allclose(mesh.measures.sum(), volume, rtol=0.01, atol=0)
    np.testing.assert_allclose(removed, power, rtol=1e-6, atol=0)
    peak = None
    if sys.platform in ("linux", "darwin"):
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    rows.append(dict(spacing_mm=spacing, tetrahedra=len(mesh.cells), nodes=len(mesh.points), mesh_seconds=meshed - start, solve_seconds=end - meshed, peak_rss_mib=peak, power_W=power, temperature_K=float(solution.temperature.max()), heat_balance=float(abs(1 - removed / power))))
print(json.dumps(rows, indent=2, allow_nan=False))
