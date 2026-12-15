"""Numerical checks for complex sparse operators and deterministic parallel assembly."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("dimension", [2, 3])
def test_complex_coefficients(*, order: int, dimension: int) -> None:
    """Compare native assembly with independent real and imaginary parts."""
    if dimension == 2:
        mesh = fem.fiber_mesh(core_radius=1, outer_radius=3, resolution=3, order=order)
    else:
        mesh = fem.box_mesh(size=(0.5, 1, 2), shape=(3, 3, 3), order=order)
    for assemble, count in [
        (mesh.mass, len(mesh.cells)),
        (mesh.stiffness, len(mesh.cells)),
        (mesh.boundary_mass, len(mesh.boundary_facets)),
    ]:
        weights = (np.linspace(0.1, 2, count) + 1j * np.linspace(-0.2, 0.3, count))[::-1]
        operator = assemble(coefficient=weights)
        expected = assemble(coefficient=weights.real).toarray() + 1j * assemble(coefficient=weights.imag).toarray()
        assert operator.dtype == np.complex128
        np.testing.assert_allclose(operator.toarray(), expected)
        np.testing.assert_allclose(operator.to_scipy().toarray(), expected)
        np.testing.assert_allclose(operator.sum(), expected.sum(), atol=1e-12)
        for axis in (0, 1):
            np.testing.assert_allclose(operator.sum(axis=axis), expected.sum(axis=axis, keepdims=True), atol=1e-12)


def test_complex_algebra() -> None:
    """Promote mixed products and preserve nonconjugating matrix multiplication."""
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(3, 3, 3))
    real = mesh.mass()
    imaginary = mesh.stiffness(coefficient=1j)
    assert real.dtype == np.float64
    assert (2 * real).dtype == np.float64
    assert (real * 1j).dtype == np.complex128
    combined = (2 - 3j) * real + imaginary - mesh.boundary_mass()
    expected = (2 - 3j) * real.toarray() + 1j * mesh.stiffness().toarray() - mesh.boundary_mass().toarray()
    assert combined[0, 0] == pytest.approx(expected[0, 0])
    np.testing.assert_allclose(combined.toarray(), expected)
    np.testing.assert_allclose((real - imaginary).toarray(), real.toarray() - imaginary.toarray())
    rng = np.random.default_rng(42)
    batch = rng.normal(size=(len(mesh.points), 3)) + 1j * rng.normal(size=(len(mesh.points), 3))
    for matrix in (real, combined):
        dense = matrix.toarray()
        np.testing.assert_allclose(matrix @ batch, dense @ batch)
        np.testing.assert_allclose(batch.T @ matrix, batch.T @ dense)
        np.testing.assert_allclose(matrix @ batch[:, 0], dense @ batch[:, 0])
        np.testing.assert_allclose(batch[:, 0] @ matrix, batch[:, 0] @ dense)
        np.testing.assert_allclose(matrix.solve(rhs=batch), np.linalg.solve(dense, batch), rtol=1e-11)
        np.testing.assert_allclose(matrix.solve(rhs=batch[:, 0].real), np.linalg.solve(dense, batch[:, 0].real), rtol=1e-11)


@pytest.mark.parametrize("order", [1, 2])
def test_harmonic_uniform_solution(*, order: int) -> None:
    """A reflecting box with constant complex source has an exact constant field."""
    mesh = fem.box_mesh(size=(0.002, 0.003, 0.004), shape=(3, 4, 5), order=order)
    reaction = 20 + 3j
    operator = mesh.stiffness(coefficient=1 / 3060) + mesh.mass(coefficient=reaction)
    loads = mesh.mass() @ np.tile([100 + 10j, 250 - 50j], (len(mesh.points), 1))
    field = operator.solve(rhs=loads)
    np.testing.assert_allclose(field * reaction, np.tile([100 + 10j, 250 - 50j], (len(field), 1)), rtol=1e-11)
    assert np.linalg.norm(operator @ field - loads) / np.linalg.norm(loads) < 1e-11


@pytest.mark.parametrize("order", [1, 2])
def test_parallel_assembly(*, order: int) -> None:
    """Verify exact CSR agreement across workers and simultaneous Python calls."""
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(13, 13, 13) if order == 1 else (7, 7, 7), order=order)
    for assemble, count in (
        (mesh.mass, len(mesh.cells)),
        (mesh.boundary_mass, len(mesh.boundary_facets)),
        (mesh.stiffness, len(mesh.cells)),
    ):
        real = np.linspace(-1, 1, count)
        for weights in (real, real + 1j * real[::-1]):
            serial = assemble(coefficient=weights, workers=1).to_scipy()
            with ThreadPoolExecutor(max_workers=2) as pool:
                jobs = [pool.submit(assemble, coefficient=weights, workers=n) for n in (2, 4)]
                for job in jobs:
                    parallel = job.result().to_scipy()
                    for key in ("indptr", "indices", "data"):
                        np.testing.assert_array_equal(getattr(parallel, key), getattr(serial, key))
    args = dict(space=mesh, diffusion=0.05, absorption=1, leakage=0.2, boundary_source=1, volume_source=2, method="cg")
    np.testing.assert_array_equal(fem.solve_diffusion(**args, workers=1), fem.solve_diffusion(**args, workers=4))


def test_parallel_modes() -> None:
    """Check that interior index elimination is independent of assembly threads."""
    mesh = fem.fiber_mesh(core_radius=4.1e-6, outer_radius=32.8e-6, resolution=6, order=2)
    args = dict(space=mesh, wavelength=1.55e-6, refractive_index=1.45)
    values, fields = fem.solve_modes(**args)
    parallel, modes = fem.solve_modes(**args, workers=3)
    np.testing.assert_allclose(values, parallel, atol=1e-12, rtol=0)
    assert abs(fields[:, 0] @ (mesh.mass() @ modes[:, 0])) == pytest.approx(1, abs=1e-10)


def test_invalid_inputs() -> None:
    """Keep real-only physics strict and reject singular or nonfinite systems."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(2, 2, 2))
    for invalid in [True, 0, 65, 2.5]:
        with pytest.raises(ValueError, match="workers"):
            mesh.stiffness(workers=invalid)
    for zero in [0, 0j]:
        with pytest.raises(RuntimeError, match="ingular"):
            mesh.mass(coefficient=zero).solve(rhs=np.ones(len(mesh.points)))
    for rhs in [np.ones(7), np.ones((8, 0)), np.full(8, np.nan * 1j)]:
        with pytest.raises(ValueError):
            mesh.mass().solve(rhs=rhs)
    with pytest.raises(ValueError):
        mesh.mass(coefficient=complex(1, np.inf))
    with pytest.raises(TypeError):
        fem.DiffusionSolver(space=mesh, diffusion=1, absorption=1j, leakage=0)
