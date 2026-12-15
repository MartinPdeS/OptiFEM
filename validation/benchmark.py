"""Compare complete diffusion scans and scalar mode errors on fixed inputs."""

import platform
from statistics import median
from time import perf_counter
import numpy as np
import OptiFEM as fem

print(platform.platform(), platform.python_version(), np.__version__, fem.__version__)
space = fem.box_mesh(size=[0.008, 0.004, 0.003], shape=(17, 9, 9))
points = space.points[space.boundary_facets].mean(axis=1)
sources = np.linspace(0.0005, 0.0075, 8)
r2 = (points[:, 0, None] - sources) ** 2 + (points[:, 1, None] - 0.002) ** 2
illumination = (points[:, 2, None] == 0) * 500 * np.exp(-r2 / 0.0005**2)
material = dict(space=space, diffusion=1 / 3060, absorption=20, leakage=0.5)
times = {"separate": [], "batch": []}
for trial in range(8):
    results = {}
    for method in list(times) if trial % 2 == 0 else list(reversed(times)):
        start = perf_counter()
        if method == "separate":
            results[method] = np.column_stack([fem.solve_diffusion(**material, boundary_source=source) for source in illumination.T])
        else:
            results[method] = fem.DiffusionSolver(**material).solve(boundary_source=illumination)
        elapsed = perf_counter() - start
        if trial:
            times[method].append(elapsed)
    np.testing.assert_allclose(results["batch"], results["separate"], rtol=1e-11, atol=1e-13)
print(f"{len(space.points)} nodes, {len(space.cells)} tetrahedra, {len(sources)} sources")
for method, samples in times.items():
    print(f"{method} median {median(samples):.5f} s, range {min(samples):.5f}–{max(samples):.5f} s")
print(f"Scan speedup {median(times['separate']) / median(times['batch']):.2f}x")

# PyFiberModes LP01 reference for the two-layer SMF-28 model at 1550 nm.
reference = 1.447490504877299
radius = 4.1e-6
for resolution in (4, 6, 8, 12):
    for order in (1, 2):
        mesh = fem.fiber_mesh(
            core_radius=radius,
            outer_radius=8 * radius,
            resolution=resolution * (3 - order),
            order=order,
        )
        radii = np.linalg.norm(mesh.points, axis=1)
        core = radii[mesh.cells[:, :3]].max(axis=1) <= radius * (1 + 1e-12)
        indices, fields = fem.solve_modes(
            space=mesh,
            wavelength=1550e-9,
            refractive_index=np.where(core, 1.450794341054928, 1.444023621703261),
        )
        print(f"P{order} {len(mesh.points):5d} nodes, n_eff = {indices[0]:.10f}, absolute error = {abs(indices[0] - reference):.3e}")
