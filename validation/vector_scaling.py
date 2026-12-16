"""Measure isolated Unix process peak RSS and median HE11 solve time at 1550 nm."""

import json
import resource
import subprocess
import sys
from time import perf_counter
import numpy as np

if len(sys.argv) == 1:
    runs = []
    for solver, resolution in [
        ("reference", 0),
        *[(str(order), level) for order in (1, 2) for level in (3, 5, 7)],
    ]:
        output = subprocess.check_output([sys.executable, __file__, solver, str(resolution)], text=True)
        result = json.loads(output.strip().splitlines()[-1])
        if solver == "reference":
            reference = result["indices"][0]
        result["error"] = max(abs(complex(*pair) - complex(*reference)) for pair in result["indices"])
        runs.append(result)
    print(json.dumps(runs, indent=2))
    sys.exit()

solver, level = sys.argv[1:]
wavelength = 1550e-9
triangles = 0
if solver == "reference":
    from PyFiberModes import HE11
    from PyFiberModes.fiber import load_fiber
    from PyFiberModes.units import ureg

    fiber = load_fiber(fiber_name="SMF28", wavelength=wavelength * ureg.meter, add_air_layer=False)
    np.testing.assert_allclose(fiber.radius.to("m").magnitude, 4.1e-6, rtol=1e-10, atol=0)
    np.testing.assert_allclose(
        fiber.index_list.magnitude,
        [np.hypot(1.444023621703261, 0.14), 1.444023621703261],
        rtol=1e-10,
    )
else:
    import OptiFEM as fem

    radius = 4.1e-6
    section = fem.fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=int(level))
    triangles = len(section.cells)
    core = np.linalg.norm(section.points[section.cells], axis=2).max(axis=1) <= radius * (1 + 1e-12)
    index = np.where(core, np.hypot(1.444023621703261, 0.14), 1.444023621703261)

times = []
for repeat in range(3):
    start = perf_counter()
    if solver == "reference":
        indices = [complex(fiber.get_effective_index(mode=HE11).magnitude)]
    else:
        indices = fem.solve_vector_modes(
            space=section,
            wavelength=wavelength,
            refractive_index=index,
            target_index=1.4475,
            count=2,
            order=int(solver),
        ).effective_indices
    times.append(perf_counter() - start)
peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
print(
    json.dumps(
        dict(
            solver=solver,
            triangles=triangles,
            seconds=float(np.median(times)),
            peak_mib=peak,
            indices=[[value.real, value.imag] for value in indices],
        )
    )
)
