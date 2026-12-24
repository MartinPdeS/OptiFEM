"""Compare fast diagonalization with the assembled tetrahedral operator."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("shape", [(3, 4, 7), (9, 6, 5)])
def test_dirichlet_box(shape):
    """Check all six face lifts and nonuniform loads in native node order."""
    size = (0.8, 1.4, 1.2)
    mesh = fem.box_mesh(size=size, shape=shape)
    solver = fem.BoxPoisson(size=size, shape=shape)
    indices = tuple(np.rint(mesh.points / solver.spacing).astype(int).T)
    free = np.setdiff1d(np.arange(len(mesh.points)), mesh.boundary_facets)
    random = np.random.default_rng(42)
    boundary = random.normal(size=shape)
    matrix = mesh.assembly_plan().assemble(diffusion=2.3)
    for _ in range(2):
        source = random.normal(size=shape)
        field = solver.solve(source=source, coefficient=2.3, boundary=boundary)
        residual = matrix @ field[indices] - source[indices] * mesh.integral_weights()
        np.testing.assert_allclose(residual[free], 0, atol=2e-13)
        fixed = np.unique(mesh.boundary_facets)
        np.testing.assert_array_equal(field[indices][fixed], boundary[indices][fixed])


def test_sine_convergence():
    """The smooth sine mode converges at second order."""
    errors = []
    for n in (9, 17, 33):
        sine = np.sin(np.linspace(0, np.pi, n))
        exact = sine[:, None, None] * sine[None, :, None] * sine
        result = fem.BoxPoisson(size=[1] * 3, shape=[n] * 3).solve(source=3 * np.pi**2 * exact, coefficient=1)
        errors.append(np.max(abs(result - exact)))
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.95)
    with pytest.raises(ValueError):
        fem.BoxPoisson(size=[1] * 3, shape=(1, 3, 7))
