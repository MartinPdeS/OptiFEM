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


@pytest.mark.parametrize("axis", range(3))
def test_layered_operator(axis):
    """Match the assembled heterogeneous P1 operator for asymmetric loads on all axes."""
    shape = (5, 6, 9)
    size = (0.8, 1.4, 1.2)
    mesh = fem.box_mesh(size=size, shape=shape)
    solver = fem.BoxPoisson(size=size, shape=shape)
    indices = tuple(np.rint(mesh.points / solver.spacing).astype(int).T)
    free = np.setdiff1d(np.arange(len(mesh.points)), mesh.boundary_facets)
    random = np.random.default_rng(42)
    boundary = random.normal(size=shape)
    source = random.normal(size=shape)
    layers = np.geomspace(0.1, 10, shape[axis] - 1)
    material = layers[indices[axis][mesh.cells].min(axis=1)]
    matrix = mesh.assembly_plan().assemble(diffusion=material)
    field = solver.solve_layers(source=source, coefficients=layers, boundary=boundary, axis=axis)
    residual = matrix @ field[indices] - source[indices] * mesh.integral_weights()
    np.testing.assert_allclose(residual[free], 0, atol=2e-13)
    np.testing.assert_array_equal(field[indices][mesh.boundary_facets], boundary[indices][mesh.boundary_facets])
    with pytest.raises(ValueError):
        solver.solve_layers(source=source, coefficients=-layers, axis=axis)


def test_coating_resistance():
    """Preserve the exact temperature and flux through a thin resistive film after bisection."""
    section = fem.rectangle_mesh(size=(1e-3, 2e-3), shape=(5, 6))
    labels = np.tile([0, 1, 1], (len(section.cells), 1)).T
    stack = fem.TetrahedralMesh.extrude(points=section.points, triangles=section.cells, heights=[0, 1e-5, 5e-5, 1e-4], labels=labels, names=("film", "base"))
    refined, _, _ = stack.refine(marked=np.flatnonzero(stack.labels == 0), lengths=[1, 1, 0.001])
    for snapshot in (stack, refined):
        space = fem.from_tetrahedra(mesh=snapshot, check_topology=True)
        thermal = fem.ThermalSolver(mesh=space, conductivity={"film": 1.0, "base": 9.0})
        thermal.set_temperature(boundary="z_min", temperature=320)
        thermal.set_temperature(boundary="z_max", temperature=300)
        state = thermal.solve()
        z = space.points[:, 2]
        np.testing.assert_allclose(state.values, 320 - 1e6 * (np.minimum(z, 1e-5) + np.maximum(z - 1e-5, 0) / 9), atol=1e-8, rtol=0)
        np.testing.assert_allclose(state.flux[:, 2], 1e6, rtol=1e-8)


def test_checked_curvature_import():
    """Reject a folded corner and accept an explicitly budgeted edge repair."""
    corners = np.vstack((np.zeros(3), np.eye(3)))
    edges = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]])
    points = np.vstack((corners, corners[edges].mean(1)))
    points[4, 0] = 0.1
    mesh = fem.TetrahedralMesh(points=points, cells=[np.arange(10)])
    with pytest.raises(ValueError, match="positive Jacobian"):
        fem.from_tetrahedra(mesh=mesh, check_topology=True)
    repaired = mesh.repair_curvature(max_shift=0.21)
    assert fem.from_tetrahedra(mesh=repaired, check_topology=True).order == 2
