"""Conservation, reuse and independent solutions for the extended APIs."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("order", [1, 2])
def test_packed_operators_and_refactor(order):
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(3, 3, 3), order=order)
    width, face = mesh.cells.shape[1], mesh.boundary_facets.shape[1]
    assert mesh.element_bytes == 8 * (len(mesh.cells) * width * (width + 1) + len(mesh.boundary_facets) * face**2)
    coefficients = dict(diffusion=np.linspace(1, 2, len(mesh.cells)), reaction=2, boundary=0.25)
    plan = mesh.assembly_plan(workers=2)
    reference = mesh.stiffness(coefficient=coefficients["diffusion"]) + mesh.mass(coefficient=2) + mesh.boundary_mass(coefficient=0.25)
    operator = plan.assemble(**coefficients)
    assert plan.storage_bytes > 0 and operator.storage_bytes > 0
    free = mesh.matrix_free(**coefficients, workers=2)
    loads = np.random.default_rng(42).normal(size=(len(mesh.points), 4))[:, ::2]
    np.testing.assert_allclose(free @ loads, reference @ loads, atol=1e-12)
    np.testing.assert_allclose(free.solve(rhs=loads), reference.solve(rhs=loads), atol=1e-8)
    solver = operator.factorize(method="ldlt")
    np.testing.assert_allclose(solver.solve(rhs=loads), reference.solve(rhs=loads), atol=1e-11)
    updated = plan.assemble(reaction=3)
    solver.refactor(matrix=updated)
    np.testing.assert_allclose(updated @ solver.solve(rhs=loads), loads, atol=1e-11)
    np.testing.assert_allclose(operator.toarray(), reference.toarray(), atol=1e-12)


@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "incomplete_cholesky", "amg"])
def test_warm_cg(preconditioner):
    plan = fem.box_mesh(size=(1, 1, 1), shape=(7, 7, 7)).assembly_plan()
    matrix = plan.assemble(reaction=1)
    exact = np.random.default_rng(5).normal(size=matrix.shape[0])
    rhs = matrix @ exact
    solver = matrix.factorize(method="auto", positive_definite=True, preconditioner=preconditioner, rtol=1e-11)
    np.testing.assert_allclose(solver.solve(rhs=rhs), exact, atol=1e-8)
    solver.solve(rhs=rhs, initial=exact)
    assert np.max(solver.iterations) == 0
    assert np.max(solver.relative_residuals) < 1e-11
    with pytest.raises(ValueError):
        solver.solve(rhs=rhs, initial=exact[:-1])


@pytest.mark.parametrize("method", ["gmres", "bicgstab"])
@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "block_jacobi"])
def test_complex_iteration(method, preconditioner):
    dense = np.diag([4 + 1j, 3, 5, 6]) + np.diag([1, 1j, -1], 1)
    rows, columns = np.nonzero(dense)
    matrix = fem.SparseMatrix.from_coo(size=4, rows=rows, columns=columns, values=dense[rows, columns])
    rhs = np.column_stack((np.arange(4) + 1j, np.zeros(4)))
    solver = matrix.factorize(method=method, preconditioner=preconditioner, blocks=2)
    np.testing.assert_allclose(solver.solve(rhs=rhs), np.linalg.solve(dense, rhs), atol=1e-10)
    with pytest.raises(ValueError):
        matrix.factorize(method=method, rtol=-1)


def test_forms_and_parallel_sampling():
    mesh = fem.rectangle_mesh(size=(1, 2), shape=(24, 24), workers=2)
    forms = fem.AffineElements(space=mesh)
    x, y = mesh.points.T
    np.testing.assert_allclose(forms.gradient(values=x + 2 * y), np.tile([1, 2], (len(mesh.cells), 1)), atol=1e-12)
    np.testing.assert_allclose(forms.divergence(values=mesh.points), 2)
    np.testing.assert_allclose(forms.curl(values=np.column_stack((-y, x))), 2)
    np.testing.assert_allclose(forms.tensor_stiffness(tensor=np.eye(2)).toarray(), mesh.stiffness().toarray(), atol=1e-12)
    np.testing.assert_allclose(forms.advection(velocity=[1, 0]) @ x, mesh.mass() @ np.ones(len(x)), atol=1e-12)
    labels = (x[mesh.cells].mean(axis=1) > 0.5).astype(int)
    assert forms.interface_mass(labels=labels).sum() == pytest.approx(2)
    axis = np.linspace(0, 1, 111)
    np.testing.assert_allclose(mesh.sample_grid(values=x + y, x=axis, y=axis, workers=3), axis[:, None] + axis, atol=1e-12)


def test_octree_and_spacing():
    tree = fem.Octree(size=(1, 1, 1))
    for _ in range(3):
        tree.refine(marked=np.arange(len(tree.centers)) == 0)
    mesh = tree.mesh()
    assert mesh.measures.sum() == pytest.approx(1)
    assert mesh.boundary_measures.sum() == pytest.approx(6)
    for _ in range(3):
        tree.coarsen(marked=np.ones(len(tree.centers), dtype=bool))
    assert len(tree.centers) == 1
    sample = fem.Sample(size=(1, 1, 1))
    sample.add_layer(name="film", thickness=0.25, resolution=(0.5, 0.5, 0.05))
    mesh = sample.mesh(resolution=(0.5, 0.5, 0.25))
    assert len(np.unique(mesh.points[:, 2])) > len(np.unique(mesh.points[:, 0]))


def test_detector_refinement():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    solver = fem.DiffusionSolver(space=mesh, diffusion=1, absorption=1, leakage=0.1)
    z = mesh.points[mesh.boundary_facets, 2].mean(axis=1)
    result = solver.solve_adaptive(boundary_source=(z == 0).astype(float), detector_weight=(z == 1).astype(float), max_iterations=3, tolerance=0)
    assert len(result.space.cells) > len(mesh.cells)
    with pytest.raises(ValueError):
        solver.solve_adaptive(boundary_source=1, detector_weight=0)


def test_waveguide_convergence():
    exact = np.sqrt(1 - (1.55 / 4) ** 2)
    errors = []
    for n in (4, 8, 16):
        mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(2 * n, n))
        mode = fem.solve_vector_modes(space=mesh, wavelength=1.55e-6, permittivity=[1, 1, 1], target_index=0.92)
        assert mode.power[0] > 0 and mode.residuals[0] < 1e-8
        errors.append(abs(mode.effective_indices[0] - exact))
    assert errors[-1] < 2.3e-5 and np.all(np.diff(np.log2(errors)) < -1.9)


def test_loss_tracking_and_dispersion():
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(12, 6))
    wavelengths = np.array([1.51, 1.53, 1.55]) * 1e-6
    index = 1 + 0.001j
    modes = fem.sweep_vector_modes(space=mesh, wavelengths=wavelengths, refractive_index=np.full((3, len(mesh.cells)), index), target_index=0.92, workers=2)
    for previous, current in zip(modes, modes[1:]):
        np.testing.assert_allclose(previous.overlap(other=current), 1, atol=1e-6)
        assert abs(current.effective_indices[0] - np.sqrt(index**2 - (current.wavelength / 4e-6) ** 2)) < 2e-4
    velocity, beta2 = fem.dispersion(wavelengths=wavelengths, effective_indices=np.ones(3))
    np.testing.assert_allclose(velocity, 299792458)
    np.testing.assert_allclose(beta2, 0, atol=1e-33)
    pml = fem.solve_vector_modes(space=mesh, wavelength=1.55e-6, refractive_index=1, target_index=0.92, pml_thickness=0.22e-6)
    assert pml.residuals[0] < 1e-8


def test_sphere_chord_and_delaunay():
    sample = fem.Sample(size=(1, 1, 1))
    with pytest.raises(ValueError):
        sample.add_sphere(name="ball", center=(0.5,) * 3, radius=0.25, chord_error=0)
    sample.add_sphere(name="ball", center=(0.5,) * 3, radius=0.25, chord_error=0.005)
    mesh = sample.mesh(resolution=0.25)
    assert mesh.measures.sum() == pytest.approx(1)
    pytest.importorskip("scipy")
    cloud = fem.delaunay_mesh(points=[[0, 0], [1, 0], [0, 1], [0.2, 0.2]])
    assert cloud.measures.sum() == pytest.approx(0.5)


def test_refactor_recovery_and_nonconvergence():
    plan = fem.rectangle_mesh(size=(1, 1), shape=(5, 5)).assembly_plan()
    matrix = plan.assemble(reaction=1)
    solver = matrix.factorize(method="ldlt")
    rhs = np.arange(matrix.shape[0])
    with pytest.raises(RuntimeError):
        solver.refactor(matrix=plan.assemble(diffusion=-1, reaction=-1))
    with pytest.raises(ValueError):
        solver.solve(rhs=rhs)
    solver.refactor(matrix=matrix)
    np.testing.assert_allclose(matrix @ solver.solve(rhs=rhs), rhs, atol=1e-11)
    for method in ("cg", "bicgstab", "gmres"):
        with pytest.raises(RuntimeError):
            matrix.factorize(method=method, max_iterations=1).solve(rhs=rhs)


def test_parallel_assembly_plan():
    space = fem.rectangle_mesh(size=(1, 1), shape=(94, 90), workers=3)
    parallel = space.assembly_plan(workers=3).assemble(reaction=0.5)
    serial = space.assembly_plan().assemble(reaction=0.5)
    data = np.random.default_rng(42).standard_normal(len(space.points))
    np.testing.assert_array_equal(parallel @ data, serial @ data)
    np.testing.assert_allclose(parallel @ data, space.matrix_free(reaction=0.5) @ data, atol=1e-12)


def test_stretched_guide_complex_index():
    # Integrating the quadratic stretch across both strips changes the
    # guide's analytic width by 2 i strength thickness / 3.
    thickness, strength = 0.25e-6, 1.2
    width = 2e-6 + 2j * thickness * strength / 3
    expected = np.sqrt(1 - (1.55e-6 / (2 * width)) ** 2)
    errors = []
    for divisions in (4, 8, 16):
        mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(2 * divisions, divisions))
        result = fem.solve_vector_modes(space=mesh, wavelength=1.55e-6, target_index=0.93 + 0.02j, refractive_index=1, pml_thickness=thickness, pml_strength=strength)
        errors.append(abs(result.effective_indices[0] - expected))
    assert errors[-1] < 1.2e-4 and np.all(np.diff(np.log2(errors)) < -1.9)


def test_longitudinal_mode_tracking():
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(24, 12))
    results = fem.sweep_vector_modes(space=mesh, wavelengths=[1.54e-6, 1.55e-6], target_index=0.50, refractive_index=1, count=2)
    for result in results:
        peak = np.max(np.abs(result.electric[:, 2]), axis=0)
        assert peak.min() < 1e-6 and peak.max() > 0.95
        expected = np.sqrt(1 - (result.wavelength / 4e-6) ** 2 - (result.wavelength / 2e-6) ** 2)
        np.testing.assert_allclose(result.effective_indices, expected, atol=0.008)
    assert np.min(np.diag(results[0].overlap(other=results[1])).real) > 0.99
