"""Measure analytic spatial convergence with adaptive and uniform meshes.

Run from the checkout with the installed engine. Output is CSV. Relative
errors use a volume-weighted RMS gradient for scalar transport, effective
index for optics, and nodal RMS for the screened slab.
"""

import csv
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem
from OptiFEM.multiphysics import VACUUM_PERMITTIVITY

writer = csv.writer(sys.stdout)
writer.writerow(["study", "level", "cells", "relative_error", "seconds"])
for physics in ("heat", "current", "electrostatic", "optical", "diffusion"):
    for profile in (1, 2):
        errors = []
        for level, intervals in enumerate((4, 8, 16)):
            start = perf_counter()
            if physics == "optical":
                # Scalar Dirichlet rectangle, TE-like sine product. SI lengths.
                width, height, wavelength = 2e-6, 1.5e-6, 1.55e-6
                guide = fem.Waveguide(size=(width, height), background=1.5)
                space = guide.mesh(resolution=intervals * 3).space
                indices, _ = fem.solve_modes(space=space, wavelength=wavelength, refractive_index=1.5, count=profile)
                exact = np.sqrt(1.5**2 - (wavelength / 2) ** 2 * ((profile / width) ** 2 + (1 / height) ** 2))
                error = abs(indices[-1] / exact - 1)
            elif physics == "diffusion":
                # Unit inward flux on z=0 with insulation elsewhere.
                space = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
                source = np.zeros(len(space.boundary_facets))
                source[space.face_indices(name="z_min")] = 1
                coefficient = 0.1 / profile
                solver = fem.DiffusionSolver(space=space, diffusion=coefficient, absorption=1, leakage=0)
                solution = solver.solve_adaptive(boundary_source=source, max_iterations=(1, 3, 6)[level], tolerance=1e-8)
                space = solution.space
                k = 1 / np.sqrt(coefficient)
                exact = np.cosh(k * (1 - space.points[:, 2])) * k / np.sinh(k)
                error = np.linalg.norm(solution.field - exact) / np.linalg.norm(exact)
            else:
                # The exact potential or temperature rise is 1 - x**p on
                # a one-metre cube. Only the right face is clamped.
                power = profile + 1
                space = fem.box_mesh(size=(1, 1, 1), shape=(intervals + 1,) * 3)
                for adaptive in (False, True):
                    if physics == "heat":
                        solver = fem.ThermalSolver(mesh=space, conductivity=2.0)
                        coefficient = 2.0
                    elif physics == "current":
                        solver = fem.CurrentSolver(mesh=space, conductivity=3.0)
                        coefficient = 3.0
                    else:
                        solver = fem.ElectrostaticSolver(mesh=space, permittivity=4.0)
                        coefficient = 4 * VACUUM_PERMITTIVITY
                    solver.set_dirichlet(boundary="x_max", value=0)
                    x = space.points[space.cells, 0].mean(axis=1)
                    solver.add_source(density=coefficient * power * (power - 1) * x ** (power - 2))
                    result = solver.solve()
                    if not adaptive:
                        marked = np.flatnonzero(x > 0.5)
                        tensors = fem.flux_metric(points=space.points, cells=space.cells, flux=result.flux, marked=marked)
                        mesh = fem.TetrahedralMesh(points=space.points, cells=space.cells)
                        fine, _, _ = mesh.refine(marked=marked, metric=tensors)
                        space = fem.FunctionSpace(points=fine.points, cells=fine.cells)
                exact = np.zeros_like(result.gradient)
                exact[:, 0] = -power * x ** (power - 1)
                error = np.sqrt(np.dot(space.measures, ((result.gradient - exact) ** 2).sum(axis=1)) / np.dot(space.measures, (exact**2).sum(axis=1)))
            writer.writerow([f"{physics}-{profile}", level + 1, len(space.cells), error, perf_counter() - start])
            errors.append(error)
        if not (errors[0] > errors[1] > errors[2] and errors[2] < 0.1):
            raise RuntimeError(f"Convergence failed for {physics}-{profile}: {errors}")
