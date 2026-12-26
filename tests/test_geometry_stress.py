"""Reproducible geometry and material extremes for the public API."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("seed", range(8))
def test_curved_area_partition(*, seed):
    """Conserve area and material labels under asymmetric inclusion refinement."""
    rng = np.random.default_rng(seed)
    centers = np.array([[-1.3, 0.12], [1.1, -0.21]]) * 1e-6
    radii = rng.uniform(0.35, 0.80, (2, 2)) * 1e-6
    exact = np.pi * np.prod(radii, axis=1)
    for step in (0.25e-6, 0.125e-6):
        mesh = fem.inclusion_mesh(size=(6e-6, 4e-6), centers=centers, radii=radii, spacing=0.6e-6, targets=[step, step], curved=True)
        assert mesh.order == 2 and np.all(mesh.measures > 0)
        areas = np.bincount(mesh.cell_labels, weights=mesh.measures)
        np.testing.assert_allclose(areas.sum(), 24e-12, rtol=1e-10, atol=0)
        np.testing.assert_allclose(areas[1:], exact, rtol=0.001, atol=0)


@pytest.mark.parametrize("contrast", [1.0, 1e3, 1e6])
def test_layered_heat_flux(*, contrast):
    """Check flux continuity through two layers in series at unit applied temperature difference."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(5, 4, 4))
    centers = mesh.points[mesh.cells].mean(axis=1)
    conductivity = np.where(centers[:, 0] < 0.5, 1.0, contrast)
    problem = fem.ThermalSolver(mesh=mesh, conductivity=conductivity)
    problem.set_dirichlet(boundary="x_min", value=1)
    problem.set_dirichlet(boundary="x_max", value=0)
    solution = problem.solve()
    expected = 2 / (1 + 1 / contrast)
    np.testing.assert_allclose(solution.values[mesh.points[:, 0] == 0.5], expected / (2 * contrast), rtol=1e-7, atol=0)
    assert np.isfinite(solution.residual)
