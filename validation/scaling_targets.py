"""Measure target-sized CPU workloads in SI units and report analytical errors.

Run from the installed checkout. Timings are seconds and exclude mesh
creation. Product percentiles are the quartiles of seven warm samples.
The slender TEM guide exercises a low-fill direct factorization.
"""

from time import perf_counter
import numpy as np
import OptiFEM as fem

print("tetrahedra, workers, product quartiles (s), norm")
mesh = fem.box_mesh(size=(1, 1, 1), shape=(45, 45, 45))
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
mesh = fem.box_mesh(size=(1, 1, 1), shape=(45, 45, 45))
for problem in [fem.ThermalSolver(mesh=mesh, conductivity=2, workers=4), fem.ElectrostaticSolver(mesh=mesh, permittivity=3, workers=4)]:
    problem.set_dirichlet(boundary="x_min", value=0)
    problem.set_dirichlet(boundary="x_max", value=1)
    start = perf_counter()
    field = problem.solve(matrix_free=True)
    print(field.kind, len(mesh.cells), perf_counter() - start, np.max(abs(field.values - mesh.points[:, 0])), field.residual, flush=True)

del problem, field, mesh
print("bar, tetrahedra, nodes, iterations, setup and solve (s), axial error (m), relative stress error")
for n in (8, 27):
    mesh = fem.box_mesh(size=(2, 1, 1), shape=(n, n, n))
    start = perf_counter()
    solid = fem.ElasticSolid(space=mesh, young=2e9, poisson=0, clamp="x_min", method="cg", workers=4)
    bar = solid.solve(tractions={"x_max": [1e6, 0, 0]})
    print("elastic", len(mesh.cells), len(mesh.points), solid.iterations, perf_counter() - start, np.max(abs(bar.displacement[:, 0] - mesh.points[:, 0] * 5e-4)), np.max(abs(bar.von_mises / 1e6 - 1)), flush=True)

del solid, bar, mesh
print("tetrahedra, unknowns, solve (s), reflection, transmission error, residual")
mesh = fem.box_mesh(size=(0.01, 0.01, 1), shape=(5, 5, 1043))
start = perf_counter()
wave = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, solver="direct", workers=4)
print(len(mesh.cells), wave.unknowns, perf_counter() - start, abs(wave.s11), abs(wave.s21 - 1), wave.residual)
