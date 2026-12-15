"""Cross-check native preconditioned CG against an independent sparse solve."""

import numpy as np
import pytest
from scipy.sparse.linalg import spsolve
import OptiFEM as fem


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "incomplete_cholesky", "auto"])
def test_batched_cg(*, order: int, preconditioner: str) -> None:
    """Reconstruct heterogeneous source vectors using consistent mass matrices."""
    mesh = fem.box_mesh(size=(0.002, 0.003, 0.004), shape=(3, 4, 5), order=order)
    diffusion = np.linspace(0.0001, 0.001, len(mesh.cells))
    absorption = np.linspace(5, 100, len(mesh.cells))
    leakage = np.linspace(0.1, 0.7, len(mesh.boundary_facets))
    rng = np.random.default_rng(42)
    surface = rng.random((len(leakage), 3))
    volume = rng.random(len(diffusion)) * 1000
    solver = fem.DiffusionSolver(
        space=mesh,
        diffusion=diffusion,
        absorption=absorption,
        leakage=leakage,
        method="cg",
        preconditioner=preconditioner,
        rtol=1e-11,
        max_iterations=500,
    )
    solution = solver.solve(boundary_source=surface, volume_source=volume)
    operator = (mesh.stiffness(coefficient=diffusion) + mesh.mass(coefficient=absorption) + mesh.boundary_mass(coefficient=leakage)).to_scipy()
    assert len(solver.iterations) == 3 and min(solver.iterations) > 0
    for i, flux in enumerate(surface.T):
        rhs = (mesh.mass(coefficient=volume) + mesh.boundary_mass(coefficient=flux)) @ np.ones(len(mesh.points))
        residual = np.linalg.norm(operator @ solution[:, i] - rhs) / np.linalg.norm(rhs)
        assert residual <= 1.01e-11
        assert solver.relative_residuals[i] == pytest.approx(residual, abs=1e-14)
        np.testing.assert_allclose(solution[:, i], spsolve(operator, rhs), rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(solver.solve(volume_source=0), 0)
    assert solver.iterations == (0,)
    assert solver.relative_residuals == (0.0,)
    np.testing.assert_allclose(solver.solve(boundary_source=surface[:, 1], volume_source=volume), solution[:, 1])


def test_iteration_limit_and_validation() -> None:
    """Report nonconvergence and fail early on incompatible solver controls."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3), order=2)
    options = dict(space=mesh, diffusion=1, absorption=0.1, leakage=0.2)
    with pytest.raises(RuntimeError, match="did not converge"):
        fem.solve_diffusion(**options, method="cg", max_iterations=1, volume_source=1)
    for invalid in [
        dict(method="unknown"),
        dict(preconditioner="jacobi"),
        dict(method="cg", preconditioner="bad"),
        dict(rtol=0),
        dict(rtol=np.nan),
        dict(max_iterations=0),
        dict(max_iterations=True),
    ]:
        with pytest.raises(ValueError):
            fem.DiffusionSolver(**options, **invalid)
    with pytest.raises(ValueError, match="Neumann"):
        fem.solve_diffusion(space=mesh, diffusion=1, absorption=0, leakage=0, method="cg", volume_source=2)


def test_adaptive_cg() -> None:
    """Carry the selected iterative solver across linear refinement steps."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    solver = fem.DiffusionSolver(space=mesh, diffusion=0.1, absorption=1, leakage=0.5, method="cg", preconditioner="incomplete_cholesky")
    result = solver.solve_adaptive(boundary_source=1, max_iterations=2)
    assert result.cell_counts[1] > result.cell_counts[0]
    reference = fem.solve_diffusion(space=result.space, diffusion=0.1, absorption=1, leakage=0.5, boundary_source=1)
    np.testing.assert_allclose(result.field, reference, rtol=1e-8)
