"""Ownership, interoperability and runtime independence of the native engine."""

import gc
import subprocess
import sys
import numpy as np
import pytest
import OptiFEM as fem


def test_native_solve_without_scipy():
    """Disallow even a lazy SciPy import while exercising both native solvers."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
sys.modules['scipy'] = None
import OptiFEM as fem
import numpy as np
mesh = fem.box_mesh(size=[1, 2, 3], shape=(3, 4, 5))
np.testing.assert_allclose(fem.solve_diffusion(space=mesh, diffusion=1, absorption=2, leakage=0, volume_source=4), 2)
ports = fem.solve_maxwell_3d(mesh=mesh, wavelength=5, solver="fgmres")
assert ports.residual <= 1e-8
box = fem.box_mesh(size=[1, 1, 1], shape=[4, 4, 4])
inside = np.max(abs(box.points[box.cells].mean(1) - 0.5), axis=1) < 1/6
particle = fem.solve_scattering_3d(mesh=box, wavelength=1, pml_depth=1/3, permittivity=np.where(inside, 1.44, 1))
assert particle.scattering > 0
fiber = fem.fiber_mesh(core_radius=4e-6, outer_radius=24e-6, resolution=4, order=2)
indices, fields = fem.solve_modes(space=fiber, wavelength=1.55e-6, refractive_index=1.45)
np.testing.assert_allclose(fields.T @ fiber.mass() @ fields, [[1.0]], atol=1e-11)
""",
        ],
        check=True,
    )


def test_mesh_lifetime():
    """Read-only mesh views keep native data alive and factors remain independent."""
    points = np.eye(4, 3, dtype=np.float64)
    mesh = fem.FunctionSpace(points=points, cells=[[0, 1, 2, 3]])
    views = [mesh.points, mesh.cells, mesh.measures, mesh.boundary_facets, mesh.boundary_measures]
    expected = [v.copy() for v in views]
    solver = fem.DiffusionSolver(space=mesh, diffusion=1, absorption=1, leakage=0)
    operator = mesh.mass()
    points[:] = 0
    del mesh
    gc.collect()
    for view, reference in zip(views, expected):
        assert not view.flags.writeable
        np.testing.assert_array_equal(view, reference)
    del views
    gc.collect()
    assert operator.sum() == pytest.approx(1 / 6)
    np.testing.assert_allclose(solver.solve(volume_source=2), 2)


def test_sparse_interoperability():
    """Validate rectangular products, CSR export, zero operators and invalid shapes."""
    mesh = fem.box_mesh(size=[2, 3, 4], shape=(3, 3, 4))
    operator = mesh.mass() + 0.1 * mesh.stiffness()
    reference = operator.to_scipy()
    assert reference.shape == operator.shape
    assert reference.nnz == operator.nnz
    np.testing.assert_allclose(operator.toarray(), reference.toarray())
    batch = np.random.default_rng(42).normal(size=(len(mesh.points), 3))
    np.testing.assert_allclose(operator @ batch, reference @ batch, atol=1e-14)
    np.testing.assert_allclose(batch.T @ operator, batch.T @ reference, atol=1e-14)
    assert mesh.mass(coefficient=0).to_scipy().nnz == 0
    with pytest.raises(ValueError):
        operator @ np.ones(2)
    with pytest.raises(IndexError):
        operator[100, 0]


def test_grid_interpolation():
    """Recover linear and quadratic functions and mark exterior coordinates."""
    mesh = fem.FunctionSpace(points=[[0, 0], [1, 0], [0, 1]], cells=[[0, 1, 2]])
    for degree, space in [(1, mesh), (2, mesh.quadratic()), (1, mesh.quadratic(circular_radii=[1]))]:
        x, y = space.points.T
        field = x**degree + 2 * y
        grid = space.sample_grid(values=field, x=[0.1, 0.2, 1.1], y=[0.2, 0.4])
        assert np.isnan(grid[:, -1]).all()
        np.testing.assert_allclose(grid[:, :2], np.array([0.1, 0.2]) ** degree + 2 * np.array([[0.2], [0.4]]), atol=1e-11)
