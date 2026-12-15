"""Polynomial reproduction, curved geometry and scalar eigenvalue accuracy."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import _native


@pytest.mark.parametrize("reverse", [True, False])
def test_quadratic_rectangle(reverse):
    """Check exact polynomial integrals on a 2 by 1 domain under both orientations."""
    cells = np.array([[0, 1, 2], [0, 2, 3]])
    linear = fem.FunctionSpace(
        points=[[0, 0], [2, 0], [2, 1], [0, 1]],
        cells=cells[:, ::-1] if reverse else cells,
    )
    space = linear.quadratic()
    assert len(space.points) == 9
    assert space.boundary_facets.shape == (4, 3)
    x, y = space.points.T
    polynomial = x**2 + y
    # Integral of (x²+y)² and of |grad(x²+y)|² over [0,2] x [0,1].
    assert polynomial @ space.mass() @ polynomial == pytest.approx(32 / 5 + 8 / 3 + 2 / 3)
    assert polynomial @ space.stiffness() @ polynomial == pytest.approx(32 / 3 + 2)
    assert space.boundary_mass().sum() == pytest.approx(6)
    assert space.boundary_measures.sum() == pytest.approx(6)
    assert space.boundary_mass(coefficient=2).sum() == pytest.approx(12)
    np.testing.assert_allclose(space.stiffness().sum(axis=1), 0, atol=1e-13)
    np.testing.assert_allclose(space.mass().toarray(), space.mass().toarray().T, atol=1e-13)


def test_curved_circle():
    """Quadratic edges approximate both circumference and area at fourth order."""
    errors = []
    for resolution in (3, 6, 12):
        space = fem.fiber_mesh(core_radius=1, outer_radius=3, resolution=resolution, order=2)
        np.testing.assert_allclose(np.linalg.norm(space.points[space.boundary_facets], axis=2), 3)
        errors.append(
            [
                abs(space.mass().sum() / (9 * np.pi) - 1),
                abs(space.boundary_mass().sum() / (6 * np.pi) - 1),
            ]
        )
    errors = np.asarray(errors)
    assert np.all(errors[1:] < errors[:-1] / 14)


def test_rectangular_waveguide():
    """Compare two scalar modes with the exact Dirichlet rectangle spectrum."""
    wavelength = 1.55e-6
    exact = np.sqrt(1.5**2 - (wavelength / 2) ** 2 * ((np.array([1, 2]) / 6e-6) ** 2 + (1 / 4e-6) ** 2))
    errors = []
    for refinement in (1, 2, 4):
        shape = (6 * refinement + 1, 4 * refinement + 1)
        grid = np.indices(shape).reshape(2, -1).T
        start = np.arange(len(grid)).reshape(shape)[:-1, :-1].ravel()
        stride = shape[1]
        cells = np.vstack(
            [
                start[:, None] + [0, stride, stride + 1],
                start[:, None] + [0, stride + 1, 1],
            ]
        )
        space = fem.FunctionSpace(points=grid * (1e-6 / refinement), cells=cells).quadratic()
        indices, fields = fem.solve_modes(space=space, wavelength=wavelength, refractive_index=1.5, count=2)
        errors.append(np.abs(indices - exact))
        np.testing.assert_allclose(fields.T @ space.mass() @ fields, np.eye(2), atol=1e-11)
        assert np.all(fields[space.boundary_facets] == 0)
    errors = np.asarray(errors)
    assert np.all(errors[1:] < errors[:-1] / 10)
    assert errors[-1].max() < 1e-5


def test_quadratic_errors():
    """Reject invalid shared nodes, folded mappings and unsafe native buffers."""
    linear = fem.FunctionSpace(points=[[0, 0], [2, 0], [2, 1], [0, 1]], cells=[[0, 1, 2], [0, 2, 3]])
    mesh = linear.quadratic()
    with pytest.raises(ValueError):
        mesh.quadratic()
    with pytest.raises(ValueError, match="index"):
        _native.quadratic_elements(mesh.points, mesh.cells + 9)
    with pytest.raises(TypeError):
        _native.quadratic_elements(mesh.points[::-1], mesh.cells)
    with pytest.raises(ValueError, match="folded"):
        points = mesh.points.copy()
        points[mesh.cells[0, 3]] = [0, 5]
        fem.FunctionSpace(points=points, cells=mesh.cells)
    cells = mesh.cells.copy()
    cells[1, 3] = 9
    with pytest.raises(ValueError, match="connectivity"):
        fem.FunctionSpace(points=np.vstack((mesh.points, mesh.points[mesh.cells[1, 3]])), cells=cells)
