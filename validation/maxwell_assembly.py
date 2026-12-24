"""Benchmark warmed native assembly including matrix allocation, excluding LU and solving."""

from time import perf_counter
import platform
import numpy as np
from OptiFEM import _native, fiber_mesh

radius = 4.1e-6
wavelength = 1550e-9
space = fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=10, order=2)
core = np.linalg.norm(space.points[space.cells[:, :3]], axis=2).max(axis=1) <= radius * (1 + 1e-12)
index = np.where(core, 1.450794341054928, 1.444023621703261)
mu = np.ones((len(core), 3), dtype=complex, order="F")
epsilon = np.asfortranarray(index[:, None] ** 2 * mu)
k0 = 2 * np.pi / wavelength
start = perf_counter()
plan = _native.MaxwellPlan(space._space, 2)
elapsed = perf_counter() - start
print(f"{platform.system()} {platform.machine()}, Python {platform.python_version()}, NumPy {np.__version__}")
print(f"{len(core)} curved triangles, {plan.size} unknowns, setup {elapsed * 1000:.2f} ms")
reference = [matrix.csr() for matrix in plan.assemble(k0, epsilon, mu, 1)]
timings = {workers: [] for workers in (1, 2, 4, 8)}
for trial in range(13):
    sequence = list(timings)
    if trial % 2:
        sequence.reverse()
    for workers in sequence:
        start = perf_counter()
        operators = plan.assemble(k0, epsilon, mu, workers)
        elapsed = perf_counter() - start
        if trial:
            timings[workers].append(1000 * elapsed)
        else:
            for operator, expected in zip(operators, reference):
                for actual, array in zip(operator.csr(), expected):
                    np.testing.assert_array_equal(actual, array)
        del operators
for workers, values in timings.items():
    low, median, high = np.percentile(values, [25, 50, 75])
    print(f"{workers} workers, median {median:.2f} ms, quartiles [{low:.2f}, {high:.2f}] ms, speedup {np.median(timings[1]) / median:.2f}x")
