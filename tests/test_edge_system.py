"""Numerical checks for three-dimensional Maxwell assembly and solution."""

import gc
import numpy as np
import pytest
from OptiFEM import _native, box_mesh, solve_maxwell_3d, solve_scattering_3d
from OptiFEM.builder import calculate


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


@pytest.mark.parametrize("order", [1, 2])
def test_gmres_scattering(order):
    """Compare phasors and integrated radiation against independent LU."""
    pytest.importorskip("scipy")
    mesh = box_mesh(size=[2e-6] * 3, shape=[7] * 3)
    inside = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 1e-6 / 3
    settings = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=2e-6 / 3, permittivity=np.where(inside, (1.2 + 0.02j) ** 2, 1), order=order, local_order=True, reconstruct=True, ellipticity=30, angular_order=6)
    reference = solve_scattering_3d(**settings, solver="direct")
    result = solve_scattering_3d(**settings, solver="iterative", workers=3)
    assert result.solver == "iterative" and result.iterations > 0 and result.residual <= 1e-8
    assert result.scattering == pytest.approx(reference.scattering, rel=1e-6, abs=0)
    np.testing.assert_allclose(result.scattered, reference.scattered, atol=2e-7)
    np.testing.assert_allclose(result.samples, reference.samples, atol=5e-7)
    centroid = -result.samples[:, :4].sum(1) / 8 + result.samples[:, 4:].sum(1) / 4
    np.testing.assert_allclose(centroid, result.scattered, atol=1e-12)
    with pytest.raises(ValueError, match="missed tolerance"):
        solve_scattering_3d(**settings, solver="iterative", max_iterations=1)


def test_port_iteration():
    """Compare guided-wave amplitudes with direct LU and test the input contract."""
    pytest.importorskip("scipy")
    mesh = box_mesh(size=[3e-7, 2.5e-7, 1e-6], shape=[4, 4, 13])
    direct = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="direct")
    iterative = solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="iterative", workers=2)
    np.testing.assert_allclose([iterative.s11, iterative.s21], [direct.s11, direct.s21], atol=1e-6)
    with pytest.raises(ValueError):
        solve_maxwell_3d(mesh=mesh, wavelength=1e-6, solver="unknown")


def test_cylinder_refinement():
    """Verify that the finer host grid increases fitted resolution in the cylinder."""
    counts = []
    for n in (6, 8, 10):
        project = dict(format=3, physics="scattering", grid=[n] * 3, size=[1.2] * 3, wavelength=1, bg=dict(n=1, loss=0), items=[dict(kind="cylinder", op="layer", center=[0] * 3, size=[0.4, 0.4, 0.6], mat=dict(n=1.45, loss=0))])
        data = calculate(project=project, solve=False)
        counts.append(sum(data["labels"]))
        assert data["localTargets"][0] <= 1 / (1.45 * 8)
    assert counts[0] < counts[1] < counts[2]
    assert data["quality"]["total"] > 16000
    assert abs(np.dot(data["labels"], data["volumes"]) / (np.pi * 0.04 * 0.6) - 1) < 0.01
