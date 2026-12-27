"""Backend parity, residual refinement and worker isolation."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import backends


@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "incomplete_cholesky", "amg"])
def test_worker_columns(preconditioner):
    """Preserve column order and results for strided, reversed and zero loads."""
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(8, 6, 5))
    matrix = mesh.assembly_plan().assemble(reaction=2)
    loads = np.random.default_rng(42).normal(size=(matrix.shape[0], 12))[::-1, ::2]
    loads[:, 1] = 0
    serial = matrix.factorize(method="cg", preconditioner=preconditioner)
    parallel = matrix.factorize(method="cg", preconditioner=preconditioner, workers=4)
    np.testing.assert_array_equal(parallel.solve(rhs=loads), serial.solve(rhs=loads))
    assert serial.iterations == parallel.iterations
    failed = matrix.factorize(method="cg", workers=3, max_iterations=1)
    with pytest.raises(RuntimeError, match="converge"):
        failed.solve(rhs=loads)
    assert failed.iterations == ()
    np.testing.assert_array_equal(failed.solve(rhs=loads[:, 1]), 0)


@pytest.mark.parametrize("backend", fem.available_backends())
def test_corrections(backend):
    """Check mixed precision against a known field including a weak component."""
    matrix = fem.SparseMatrix.from_coo(size=3, rows=[0, 1, 1, 2, 2], columns=[0, 1, 2, 1, 2], values=[1e-8, 3, -1, -1, 2])
    expected = np.array([[1.0, -1.0, 0.0], [1.0, 2.0, 0.0], [3.0, 5.0, 0.0]])
    loads = matrix @ expected
    solver = matrix.factorize(method="cg", backend=backend, precision="mixed", rtol=1e-12)
    np.testing.assert_allclose(solver.solve(rhs=loads), expected, rtol=1e-10)
    assert max(solver.relative_residuals) <= 1e-12
    solver.solve(rhs=loads, initial=expected)
    assert solver.iterations == (0, 0, 0)
    single = matrix.factorize(method="cg", backend=backend, precision="float32", rtol=1e-5)
    np.testing.assert_allclose(single.solve(rhs=loads), expected, rtol=1e-5)
    if backend != "metal":
        double = matrix.factorize(method="cg", backend=backend, rtol=1e-12)
        np.testing.assert_allclose(double.solve(rhs=loads), expected, rtol=1e-10)


@pytest.mark.parametrize("backend", fem.available_backends())
def test_diffusion_and_voltage(backend):
    """Compare broadcast source loads with LDLT and verify a linear capacitor potential."""
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(5, 4, 3))
    options = dict(space=mesh, diffusion=0.25, absorption=0.2, leakage=0.45)
    loads = dict(volume_source=0.3, boundary_source=np.random.default_rng(1).random((len(mesh.boundary_facets), 2)))
    solver = fem.DiffusionSolver(**options, method="cg", backend=backend, precision="mixed")
    np.testing.assert_allclose(solver.solve(**loads), fem.solve_diffusion(**options, **loads), rtol=1e-8)
    capacitor = fem.ElectrostaticSolver(mesh=mesh, permittivity=3)
    capacitor.set_voltage(boundary="x_min", voltage=3)
    capacitor.set_voltage(boundary="x_max", voltage=0)
    field = capacitor.solve(backend=backend, precision="mixed")
    np.testing.assert_allclose(field.values, 3 * (1 - mesh.points[:, 0]), atol=1e-10)
    assert field.backend == backend


def test_device_policy():
    """Reject unsupported combinations and unavailable explicit devices."""
    matrix = fem.SparseMatrix.from_coo(size=1, rows=[0], columns=[0], values=[1.0])
    assert matrix.factorize(method="cg", backend="auto").backend == "cpu"
    for settings in (dict(method="cg", backend="metal"), dict(method="lu", backend="cuda"), dict(method="cg", workers=0), dict(method="cg", precision="half"), dict(method="cg", backend="invalid")):
        with pytest.raises(ValueError):
            matrix.factorize(**settings)
    for name in {"metal", "cuda"} - set(fem.available_backends()):
        with pytest.raises(RuntimeError):
            matrix.factorize(method="cg", backend=name, precision="mixed")


@pytest.mark.parametrize("backend", fem.available_backends())
def test_many_sources(backend):
    """Cover chunk boundaries, a partial warm start and independent iteration budgets."""
    mesh = fem.box_mesh(size=(1, 2, 1), shape=(5, 4, 3))
    matrix = mesh.assembly_plan().assemble(reaction=2)
    fields = np.random.default_rng(16).normal(size=(matrix.shape[0], 35))
    fields[:, 32] = 0
    initial = np.zeros_like(fields)
    initial[:, 1] = fields[:, 1]
    loads = matrix @ fields
    solver = matrix.factorize(method="cg", backend=backend, precision="mixed", max_iterations=500)
    np.testing.assert_allclose(solver.solve(rhs=loads, initial=initial), fields, rtol=1e-8, atol=1e-8)
    assert solver.iterations[1] == solver.iterations[32] == 0
    with pytest.raises(RuntimeError, match="converge"):
        matrix.factorize(method="cg", backend=backend, precision="mixed", max_iterations=1).solve(rhs=loads)


def test_matrix_free_batch():
    """Compare a multiworker matrix-free solve with independently generated nodal data."""
    mesh = fem.box_mesh(size=(1, 2, 1), shape=(5, 4, 3))
    operator = mesh.matrix_free(reaction=2, workers=3)
    expected = np.random.default_rng(9).normal(size=(len(mesh.points), 5))
    expected[:, 2] = 0
    fields = operator.solve(rhs=operator @ expected)
    np.testing.assert_allclose(fields, expected, rtol=1e-8, atol=1e-8)


def test_auto_selection(monkeypatch):
    """Exercise device and precision selection independently of installed drivers."""
    calls = []

    def runtime(*, backend):
        calls.append(backend)
        if backend == "cuda":
            raise RuntimeError("No NVIDIA device")
        return object()

    monkeypatch.setattr(backends, "_runtime", runtime)
    assert backends.select_backend(backend="auto", precision="float64", size=120000, compatible=True) == "cpu"
    assert calls == ["cuda"]
    assert backends.select_backend(backend="auto", precision="mixed", size=120000, compatible=True) == "metal"


def test_automatic_precision():
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(12, 8))
    capacitor = fem.ElectrostaticSolver(mesh=mesh, permittivity=3)
    capacitor.set_voltage(boundary="x_min", voltage=3)
    capacitor.set_voltage(boundary="x_max", voltage=0)
    field = capacitor.solve(backend="auto", precision="auto")
    assert field.precision == "float64" and field.backend == "cpu"
    np.testing.assert_allclose(field.values, 3 * (1 - mesh.points[:, 0]), atol=1e-10)


def test_remesh_warm_start():
    mesh = fem.rectangle_mesh(size=(1, 0.7), shape=(12, 8))
    previous = None
    for level in range(3):
        model = fem.ElectrostaticSolver(mesh=mesh, permittivity=3)
        model.set_voltage(boundary="x_min", voltage=level + 1.0)
        model.set_voltage(boundary="x_max", voltage=0)
        previous = model.solve(backend="cpu", previous=previous, matrix_free=level == 2)
        np.testing.assert_allclose(previous.values, (level + 1) * (1 - mesh.points[:, 0]), atol=1e-8)
        mesh = mesh.refine(marked=mesh.points[mesh.cells, 0].mean(1) < 0.25)
