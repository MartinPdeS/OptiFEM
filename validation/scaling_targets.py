"""Measure target-sized CPU workloads in SI units and report analytical errors.

Run from the installed checkout. Timings are seconds and exclude mesh
creation. Product percentiles are the quartiles of seven warm samples.
The slender TEM guide exercises a low-fill direct factorization.
Use --large to exercise the million-element scalar and half-million
element elasticity cases. RSS is cumulative across the process.
"""

import argparse
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--large", action="store_true")
large = parser.parse_args().large
side = 57 if large else 45
print("tetrahedra, workers, product quartiles (s), norm")
mesh = fem.box_mesh(size=(1, 1, 1), shape=(side,) * 3)
data = np.random.default_rng(42).standard_normal(len(mesh.points))
for workers in [1, 4]:
    op = mesh.matrix_free(reaction=1, workers=workers)
    u = op @ data
    times = []
    for i in range(7):
        start = perf_counter()
        v = op @ data
        times.append(perf_counter() - start)
    print(len(mesh.cells), workers, np.percentile(times, [25, 50, 75]), np.linalg.norm(v), flush=True)

del op, mesh
print("field, tetrahedra, solve (s), maximum error (K or V), free residual")
mesh = fem.box_mesh(size=(1, 1, 1), shape=(side,) * 3)
for problem in [fem.ThermalSolver(mesh=mesh, conductivity=2, workers=4), fem.ElectrostaticSolver(mesh=mesh, permittivity=3, workers=4)]:
    problem.set_dirichlet(boundary="x_min", value=0)
    problem.set_dirichlet(boundary="x_max", value=1)
    start = perf_counter()
    field = problem.solve(matrix_free=True)
    np.testing.assert_allclose(field.values, mesh.points[:, 0], rtol=0, atol=1e-6)
    print(field.kind, len(mesh.cells), perf_counter() - start, np.max(abs(field.values - mesh.points[:, 0])), field.residual, flush=True)

del problem, field, mesh
print("bar, tetrahedra, nodes, iterations, setup and solve (s), axial error (m), relative stress error")
for n in (8, 45 if large else 27):
    mesh = fem.box_mesh(size=(2, 1, 1), shape=(n, n, n))
    start = perf_counter()
    solid = fem.ElasticSolid(space=mesh, young=2e9, poisson=0, clamp="x_min", method="cg", workers=4)
    bar = solid.solve(tractions={"x_max": [1e6, 0, 0]})
    np.testing.assert_allclose(bar.displacement[:, 0], mesh.points[:, 0] * 5e-4, rtol=0, atol=1e-8)
    print("elastic", len(mesh.cells), len(mesh.points), solid.iterations, perf_counter() - start, np.max(abs(bar.displacement[:, 0] - mesh.points[:, 0] * 5e-4)), np.max(abs(bar.von_mises / 1e6 - 1)), flush=True)

del solid, bar, mesh
print("tetrahedra, unknowns, solve (s), reflection, transmission error, residual")
mesh = fem.box_mesh(size=(0.01, 0.01, 1), shape=(5, 5, 2606 if large else 1043))
start = perf_counter()
wave = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, solver="direct", workers=4)
print(len(mesh.cells), wave.unknowns, perf_counter() - start, abs(wave.s11), abs(wave.s21 - 1), wave.residual)

np.testing.assert_allclose([wave.s11, wave.s21], [0, 1], atol=2e-4, rtol=0)
del mesh, wave
if large:
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(500, 500))
    odd = np.arange(1, 1000, 2)
    reference = (1 - 192 / np.pi**5 * np.sum(np.tanh(odd * np.pi / 2) / odd**5)) / 12
    start = perf_counter()
    velocity, rate = fem.duct_flow(space=mesh, viscosity=2, pressure_drop_per_length=2)
    print("square duct, triangles, seconds, relative flow error", len(mesh.cells), perf_counter() - start, abs(rate / reference - 1))
    np.testing.assert_allclose(rate, reference, rtol=3e-5, atol=0)
    del mesh, velocity
    mesh = fem.rectangle_mesh(size=(4e-6, 2e-6), shape=(500, 250))
    reference = np.sqrt(1.5**2 - (1.55 / 2) ** 2 * (1 / 4**2 + 1 / 2**2))
    start = perf_counter()
    indices, _ = fem.solve_modes(space=mesh, wavelength=1.55e-6, refractive_index=1.5)
    print("scalar mode, triangles, seconds, absolute index error", len(mesh.cells), perf_counter() - start, abs(indices[0] - reference))
    np.testing.assert_allclose(indices[0], reference, rtol=0, atol=5e-6)

if sys.platform in ("darwin", "linux"):
    import resource

    print("Process high water mark (MiB)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024))
