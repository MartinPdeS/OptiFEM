"""Repeated diffusion solves, volume loads and singularity checks."""

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve
import OptiFEM as fem


def test_source_batch():
    """Check batch and scalar solutions with heterogeneous material parameters."""
    space = fem.box_mesh(size=[1, 2, 3], shape=(4, 5, 6))
    diffusion = 1 + np.arange(len(space.cells)) % 3
    absorption = np.linspace(0.01, 0.3, len(space.cells))
    leakage = np.linspace(0.1, 1.1, len(space.boundary_facets))
    solver = fem.DiffusionSolver(space=space, diffusion=diffusion, absorption=absorption, leakage=leakage)
    random = np.random.default_rng(42)
    sources = random.uniform(size=(len(space.boundary_facets), 4))
    internal = random.uniform(size=(len(space.cells), 4))
    solutions = solver.solve(boundary_source=sources, volume_source=internal)
    operator = space.stiffness(coefficient=diffusion) + space.mass(coefficient=absorption) + space.boundary_mass(coefficient=leakage)
    for i in range(4):
        load = space.boundary_mass(coefficient=sources[:, i]) + space.mass(coefficient=internal[:, i])
        reference = spsolve(operator.to_scipy(), load @ np.ones(len(space.points)))
        np.testing.assert_allclose(solutions[:, i], reference, rtol=1e-12)
    np.testing.assert_allclose(
        solver.solve(boundary_source=sources[:, :1], volume_source=internal[:, :1]),
        solutions[:, :1],
    )
    shared = solver.solve(boundary_source=sources, volume_source=0.25)
    np.testing.assert_allclose(
        shared,
        solver.solve(boundary_source=sources) + solver.solve(volume_source=0.25)[:, None],
    )
    for invalid in [np.ones((2, 3)), sources[:, :0], np.nan]:
        with pytest.raises(ValueError):
            solver.solve(boundary_source=invalid)
    with pytest.raises(ValueError):
        solver.solve()
    with pytest.raises(ValueError, match="column"):
        solver.solve(volume_source=internal[:, :2], boundary_source=sources)


def test_uniform_volume_source():
    """Constant isotropic volume generation balances absorption exactly."""
    space = fem.box_mesh(size=[0.002, 0.004, 0.003], shape=(5, 4, 3))
    fluence = fem.solve_diffusion(space=space, diffusion=0.0004, absorption=20, leakage=0, volume_source=500)
    np.testing.assert_allclose(fluence, 25, rtol=1e-12)


def test_disconnected_mesh():
    """One anchored component cannot constrain a separate Neumann component."""
    points = np.vstack((np.zeros(3), np.eye(3)))
    space = fem.FunctionSpace(points=np.vstack((points, points + 2)), cells=np.arange(8).reshape(2, 4))
    with pytest.raises(ValueError, match="component"):
        fem.DiffusionSolver(space=space, diffusion=1, absorption=[0, 1], leakage=0)
