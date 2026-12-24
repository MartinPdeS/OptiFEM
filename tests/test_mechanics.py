"""Independent bar solutions and modal checks."""

import numpy as np
import pytest
import OptiFEM as fem


def test_bar():
    """Uniaxial extension, support force and equivalent stress."""
    mesh = fem.box_mesh(size=(2, 1, 1), shape=(5, 3, 3))
    solid = fem.ElasticSolid(space=mesh, young=2e9, poisson=0, clamp="x_min")
    result = solid.solve(tractions={"x_max": [1e6, 0, 0]})
    np.testing.assert_allclose(result.displacement[:, 0], (mesh.points[:, 0] - mesh.points[:, 0].min()) * 5e-4, atol=1e-14)
    np.testing.assert_allclose(result.von_mises, 1e6)
    np.testing.assert_allclose(result.reactions.sum(axis=0), [-1e6, 0, 0], atol=1e-7)
    thermal = solid.solve(temperature_change=50, expansion=1e-5, imposed_strain=np.diag([0, -5e-4, -5e-4]))
    np.testing.assert_allclose(thermal.displacement, result.displacement, atol=1e-14)
    np.testing.assert_allclose(thermal.stress, 0, atol=1e-6)
    with pytest.raises(ValueError):
        fem.ElasticSolid(space=mesh, young=1, poisson=0.5, clamp="x_min")


def test_modes():
    """Check mass orthogonality and independent dense eigenvalues."""
    mesh = fem.box_mesh(size=(2, 1, 1), shape=(4, 3, 3))
    solid = fem.ElasticSolid(space=mesh, young=1e6, poisson=0.25, clamp="x_min")
    freq, modes = solid.modes(density=1000, count=2)
    mass = np.kron(np.eye(3), mesh.mass(coefficient=1000).toarray())
    free = np.setdiff1d(np.arange(len(mass)), solid.fixed)
    sub = np.ix_(free, free)
    root = np.linalg.inv(np.linalg.cholesky(mass[sub]))
    exact = np.linalg.eigvalsh(root @ solid.matrix.toarray()[sub] @ root.T)
    np.testing.assert_allclose(freq, np.sqrt(exact[:2]) / (2 * np.pi), rtol=1e-8)
    vectors = modes.transpose(1, 0, 2).reshape(-1, 2)
    np.testing.assert_allclose(vectors.T @ mass @ vectors, np.eye(2), atol=1e-10)


def test_grading():
    """Grading preserves volume and clusters layers at both faces."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 5), grading=(1, 1, 2))
    np.testing.assert_allclose(np.unique(mesh.points[:, 2]), [0, 0.125, 0.5, 0.875, 1])
    assert mesh.measures.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 5), grading=(1, 0, 1))


def test_duct():
    """Compare with the standing wave in a closed one-metre duct."""
    errors = []
    for n in (6, 12, 24):
        mesh = fem.box_mesh(size=(1, 0.1, 0.1), shape=(n + 1, 3, 3))
        p = fem.acoustic_pressure(space=mesh, speed=340, frequency=50, drive="x_min")
        k = 2 * np.pi * 50 / 340
        exact = np.cos(k * (1 - mesh.points[:, 0])) / np.cos(k)
        errors.append(np.sqrt(np.mean(abs(p - exact) ** 2)))
    assert errors[-1] < 0.001 and errors[-1] < errors[0] / 5


def test_slab():
    """Compare the flux in a uniform current sheet with Ampère law."""
    errors = []
    for n in (5, 9, 17):
        mesh = fem.rectangle_mesh(size=(1, 1), shape=(n, n))
        x = mesh.points[:, 0] - mesh.points[:, 0].mean()
        a, b = fem.magnetostatic_2d(space=mesh, permeability=2, current_density=3, grounded=["x_min", "x_max"])
        errors.append(np.sqrt(np.mean((b[:, 1] - 6 * x[mesh.cells].mean(axis=1)) ** 2)))
        assert np.max(abs(a - 3 * (0.25 - x * x))) < 0.03
    assert errors[-1] < errors[0] / 3
