"""Numerical parity for element products, moving meshes and disk-backed cases."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("workers", [1, 2])
def test_element_maxwell(workers):
    """Match LU with lossy materials, a PML and constrained edge rows."""
    mesh = fem.box_mesh(size=(0.2, 0.2, 1), shape=(4, 4, 9))
    eps = np.where(mesh.points[mesh.cells, 2].mean(1) < 0.4, 1.3 + 0.02j, 1)
    settings = dict(mesh=mesh, wavelength=1, pml_depth=0.25, permittivity=eps)
    direct = fem.solve_maxwell_3d(**settings, solver="direct")
    result = fem.solve_maxwell_3d(**settings, solver="matrix_free", rtol=1e-10, workers=workers)
    assert result.solver == "matrix_free" and result.residual <= 1e-10
    np.testing.assert_allclose(result.electric, direct.electric, atol=2e-8)
    np.testing.assert_allclose(result.magnetic, direct.magnetic, atol=2e-10)
    with pytest.raises(fem.ConvergenceError, match="missed tolerance"):
        fem.solve_maxwell_3d(**settings, solver="matrix_free", max_iterations=1)


def test_geometry_and_parallel(tmp_path):
    """Change one interior coordinate and compare each case to full reintegration."""
    mesh = fem.box_mesh(size=(0.2, 0.2, 1), shape=(3, 3, 7))
    plan = fem.MaxwellGeometry(mesh=mesh)
    plan.update(mesh=mesh)
    assert plan.updated_cells == 0
    points = mesh.points.copy()
    node = np.argmin(np.linalg.norm(points - [0.1, 0.1, 0.5], axis=1))
    points[node, 0] += 0.01
    moved = fem.FunctionSpace(points=points, cells=mesh.cells)
    plan.update(mesh=moved)
    assert plan.updated_cells == np.count_nonzero(mesh.cells == node)
    with pytest.raises(ValueError, match="Connectivity"):
        plan.update(mesh=fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3)))
    waves = [1.1, 1.0, 1.1, 0.95]

    def material(wavelength):
        """Use a different passive medium at each wavelength."""
        return 1 + 0.02j * wavelength

    for index, solution in enumerate(plan.sweep(wavelengths=waves, permittivity=material, jobs=2, field_directory=tmp_path / "plan")):
        ref = fem.solve_maxwell_3d(mesh=moved, wavelength=waves[index], permittivity=material(waves[index]))
        assert isinstance(solution.electric, np.memmap)
        np.testing.assert_allclose(solution.electric, ref.electric, atol=1e-11)
        assert abs(solution.s21 - ref.s21) < 1e-11
    parallel = fem.sweep_maxwell_3d(mesh=moved, wavelengths=waves, jobs=3)
    serial = fem.sweep_maxwell_3d(mesh=moved, wavelengths=waves)
    for result, reference in zip(parallel, serial):
        np.testing.assert_allclose(result.electric, reference.electric)
    with pytest.raises(ValueError):
        plan.sweep(wavelengths=[1], jobs=8, workers=9)


def test_cached_vcycle():
    """Warm-start with changed reaction and independently recompute the residual."""
    coarse = fem.rectangle_mesh(size=(1, 1), shape=(6, 6))
    hierarchy = fem.GeometricMultigrid(coarse=coarse, levels=3, reaction=1)
    operator = hierarchy.space.matrix_free(reaction=1.1)
    load = hierarchy.space.integral_weights()
    assert load @ hierarchy.precondition(residual=load) > 0
    field = hierarchy.solve(rhs=load, operator=operator, initial=hierarchy.solve(rhs=load))
    np.testing.assert_allclose(field, 1 / 1.1, rtol=1e-8)
    hierarchy.solve(rhs=load, operator=operator, initial=field)
    assert hierarchy.iterations == 0
    with pytest.raises(ValueError):
        hierarchy.solve(rhs=load, operator=coarse.matrix_free(reaction=1))


def test_dataset(tmp_path):
    """Missing cases resume under a different rank count without overwrites."""
    directory = tmp_path / "sweep"
    dataset = fem.SweepDataset.create(directory=directory, cases=[dict(value=i) for i in range(9)])

    def field(*, value):
        """Make a noncontiguous complex field."""
        return (np.arange(12) + value * 1j)[::-2]

    assert dataset.run(solve=field, rank=1, ranks=2, jobs=2) == 4
    with pytest.raises(FileNotFoundError):
        dataset[0]
    with pytest.raises(ValueError):
        dataset.run(solve=lambda **kwargs: np.array([np.nan]))
    assert not list(directory.glob("*.tmp"))
    reopened = fem.SweepDataset(directory=directory)
    assert reopened.run(solve=field, jobs=3) == 5
    assert dataset.run(solve=field) == 0
    for i in range(9):
        assert isinstance(dataset[i], np.memmap) and not dataset[i].flags.writeable
        np.testing.assert_array_equal(dataset[i], field(value=i))
    with pytest.raises(FileExistsError):
        fem.SweepDataset.create(directory=directory, cases=[{}])


def test_sweep_memory(tmp_path):
    dataset = fem.SweepDataset.create(directory=tmp_path / "limited", cases=[dict(n=n) for n in range(1, 4)])
    records = []
    with pytest.raises(MemoryError):
        dataset.run(solve=lambda n: np.zeros(n), memory_bytes=1, case_bytes=5)
    dataset.run(solve=lambda n: np.zeros(n), jobs=3, memory_bytes=10, case_bytes=6, monitor=lambda **data: records.append(data))
    assert [r["output_bytes"] for r in records] == [8, 16, 24]
