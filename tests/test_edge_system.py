"""Numerical checks for three-dimensional Maxwell assembly and solution."""

import gc
import numpy as np
import pytest
from OptiFEM import ConvergenceError, _native, box_mesh, solve_maxwell_3d, solve_scattering_3d, sweep_maxwell_3d


def test_native_moments():
    """Check exact simplex integrals, ownership, empty batches and input errors."""
    gradients = np.vstack((-np.ones(3), np.eye(3))).reshape(1, 12)
    sites = (1 - 1 / np.sqrt(5)) / 4 + np.eye(4) / np.sqrt(5)
    params = [np.tile(gradients, (1024, 1))[::-1], np.ones((1024, 3)), np.ones((1024, 3)), np.ones((1024, 4)), np.array([1j, 0, 0]), sites, np.ones(4) / 4, 1, 2]
    matrix, load = _native.maxwell_elements(*params)
    params[0][:] = 0
    gc.collect()
    # W01 = (λ0 + λ1, λ1, λ1), curl squared = 8. Normalized
    # moments are E[λi²] = 1/10 and E[λi λj] = 1/20.
    np.testing.assert_allclose(matrix[:, 0], 8 - 0.5)
    np.testing.assert_allclose(load[:, 0], 0.5j)
    np.testing.assert_allclose(matrix.reshape(-1, 6, 6), matrix.reshape(-1, 6, 6).transpose(0, 2, 1))
    with pytest.raises(ValueError, match="integration"):
        _native.maxwell_elements(np.zeros((1, 11)), *params[1:])
    empty = _native.maxwell_elements(*(a[:0] for a in params[:4]), *params[4:])
    assert empty[0].shape == (0, 36)
    with pytest.raises((TypeError, ValueError)):
        _native.maxwell_elements(np.zeros((2, 2, 2)), *params[1:])


@pytest.mark.parametrize("order, method", [(1, "iterative"), (2, "iterative"), (1, "matrix_free"), (2, "matrix_free"), (1, "auxiliary")])
def test_gmres_scattering(order, method):
    """Compare phasors and integrated radiation against independent LU."""
    mesh = box_mesh(size=[2e-6] * 3, shape=[7] * 3)
    inside = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 1e-6 / 3
    settings = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=2e-6 / 3, permittivity=np.where(inside, (1.2 + 0.02j) ** 2, 1), order=order, local_order=True, reconstruct=True, ellipticity=30, angular_order=6)
    reference = solve_scattering_3d(**settings, solver="direct")
    result = solve_scattering_3d(**settings, solver=method, workers=3)
    assert result.solver == method and result.iterations > 0 and result.residual <= 1e-8
    assert result.scattering == pytest.approx(reference.scattering, rel=1e-6, abs=0)
    np.testing.assert_allclose(result.scattered, reference.scattered, atol=2e-7)
    np.testing.assert_allclose(result.samples, reference.samples, atol=5e-7)
    centroid = -result.samples[:, :4].sum(1) / 8 + result.samples[:, 4:].sum(1) / 4
    np.testing.assert_allclose(centroid, result.scattered, atol=1e-12)
    with pytest.raises(ConvergenceError, match="missed tolerance"):
        solve_scattering_3d(**settings, solver=method, max_iterations=1)


def test_port_iteration():
    """Compare guided-wave amplitudes with direct LU and test the input contract."""
    mesh = box_mesh(size=[3e-7, 2.5e-7, 1e-6], shape=[4, 4, 13])
    direct = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="direct")
    iterative = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="iterative", workers=2)
    np.testing.assert_allclose([iterative.s11, iterative.s21], [direct.s11, direct.s21], atol=1e-6)
    with pytest.raises(ValueError):
        solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="unknown")


@pytest.mark.parametrize("method", ["iterative", "fgmres", "auxiliary"])
def test_restart_history(method):
    """Compare the complex fields to LU after several short restart cycles."""
    mesh = box_mesh(size=[3e-7, 2.5e-7, 1e-6], shape=[4, 4, 13])
    direct = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="direct")
    result = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver=method, restart=16, rtol=1e-9)
    assert result.iterations > 16
    assert len(result.residual_history) == 1 + (result.iterations + 15) // 16
    assert result.residual_history[0] == 1
    assert result.residual_history[-1] == result.residual <= 1e-9
    np.testing.assert_allclose(result.electric, direct.electric, atol=1e-7, rtol=1e-7)
    with pytest.raises(ConvergenceError, match="missed tolerance"):
        solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver=method, max_iterations=2, restart=1)


def test_native_scattering_parallel():
    """Exercise parallel sparse rows and flexible corrections with a lossy inclusion."""
    mesh = box_mesh(size=[2e-6] * 3, shape=[10] * 3)
    inside = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 1e-6 / 3
    settings = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=4e-6 / 9, permittivity=np.where(inside, (1.2 + 0.02j) ** 2, 1), angular_order=6)
    result = solve_scattering_3d(**settings, solver="fgmres", workers=2)
    assert result.unknowns >= 4096
    auto = solve_scattering_3d(**settings)
    assert auto.solver == "fgmres" and auto.residual <= 1e-8
    fallback = solve_scattering_3d(**settings, max_iterations=1)
    assert fallback.solver == "direct" and fallback.residual <= 1e-8
    np.testing.assert_allclose(auto.amplitude, fallback.amplitude, atol=2e-14, rtol=1e-6)
    reference = solve_scattering_3d(**settings, solver="direct")
    np.testing.assert_allclose(result.amplitude, reference.amplitude, atol=2e-14, rtol=1e-6)
    assert result.absorption == pytest.approx(reference.absorption, rel=1e-6, abs=0)
    assert result.residual_history[-1] <= 1e-8


def test_sweep_blocks():
    """Compare reused blocks with independent single-frequency assembly in SI."""
    mesh = box_mesh(size=(2e-7, 2e-7, 1e-6), shape=(3, 3, 17))
    depth = mesh.points[mesh.cells, 2].mean(1)
    settings = dict(mesh=mesh, permittivity=np.where(abs(depth - 5e-7) < 1.25e-7, (1.4 + 0.01j) ** 2, 1.0), port_index=1.0)
    wavelengths = np.array([1.3e-6, 1.1e-6, 1.3e-6, 1e-6])[::-1]
    sweep = sweep_maxwell_3d(wavelengths=wavelengths, **settings)
    for wavelength, result in zip(wavelengths, sweep, strict=True):
        reference = solve_maxwell_3d(wavelength=wavelength, **settings)
        np.testing.assert_allclose([result.s11, result.s21], [reference.s11, reference.s21], atol=1e-11, rtol=0)
        np.testing.assert_allclose(result.electric, reference.electric, atol=1e-11, rtol=0)
    for invalid in [[], [0], [np.nan], [[1.0]]]:
        with pytest.raises(ValueError):
            sweep_maxwell_3d(wavelengths=invalid, **settings)
    with pytest.raises(TypeError, match="real numeric"):
        sweep_maxwell_3d(wavelengths=[1j], **settings)
    for restart in [0, -1, True, 1.5, 2**32]:
        with pytest.raises(ValueError, match="restart"):
            solve_maxwell_3d(wavelength=1e-6, restart=restart, **settings)


def test_native_edge_inputs():
    """Reject invalid local shapes and unavailable degrees before assembly."""
    local = np.ones((1, 36), complex)
    cells = np.arange(4).reshape(1, 4)
    indices = np.arange(6).reshape(1, 6)
    args = (np.ones(6), "iterative", 1e-8, 3, 3, 1, False)
    for blocks, numbers in [(local[:, :-1], indices), (local, indices + 1), (local * np.nan, indices), (local, indices * 0)]:
        with pytest.raises(ValueError):
            _native.solve_edges(blocks, cells, numbers, *args)


@pytest.mark.parametrize("with_scipy", [False, True])
def test_layered_etalon_auto(monkeypatch, with_scipy):
    """Check P09 against the lossless slab and both automatic solver paths."""
    if with_scipy:
        pytest.importorskip("scipy")
    else:
        monkeypatch.setattr("OptiFEM.fullwave.find_spec", lambda name: None)
    mesh = box_mesh(size=(3e-7, 2.5e-7, 1e-6), shape=(7, 7, 73))
    depth = mesh.points[mesh.cells, 2].mean(axis=1)
    result = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, permittivity=np.where(abs(depth - 0.5e-6) < 0.125e-6, 2.25, 1.0))
    assert result.residual <= 1e-8
    assert result.solver == ("auxiliary" if with_scipy else "direct")
    phase = np.exp(2j * np.pi * 1.5 / 4)
    reflectance = abs(-0.2 * (1 - phase**2) / (1 - 0.04 * phase**2)) ** 2
    assert abs(result.s11) ** 2 == pytest.approx(reflectance, rel=0.04)
    assert abs(result.s11) ** 2 + abs(result.s21) ** 2 == pytest.approx(1, abs=2e-5)
