"""Accuracy and memory-path checks for large-model workflows."""

import numpy as np
import pytest
import OptiFEM as fem


def test_wall_and_gap():
    """Planar cuts resolve the gap without global tangential refinement."""
    sample = fem.Sample(size=(1, 1, 1))
    sample.add_box(name="left", origin=(0, 0, 0), size=(0.49, 1, 1))
    sample.add_box(name="right", origin=(0.51, 0, 0), size=(0.49, 1, 1))
    sample.feature_sizing(intervals=3)
    sample.boundary_layers(face="z_max", first=0.01, count=3, growth=2)
    mesh = sample.mesh(resolution=0.25)
    x, y, z = [np.unique(v) for v in mesh.points.T]
    np.testing.assert_allclose(x[(x >= 0.49) & (x <= 0.51)], np.linspace(0.49, 0.51, 4))
    np.testing.assert_allclose(y, np.linspace(0, 1, 5))
    np.testing.assert_allclose(z[-4:], [0.93, 0.97, 0.99, 1])
    assert mesh.measures.sum() == pytest.approx(1)
    with pytest.raises(ValueError):
        sample.boundary_layers(face="z_min", first=0.7, count=2)


def test_curved_tetrahedra():
    """Map a unit box to height 1 + x(1-x)/4 and integrate 1 and |grad x|²."""
    box = fem.box_mesh(size=(1, 1, 1), shape=(2, 2, 2))

    def project(points):
        """Bend just the upper surface."""
        x, _, z = points.T
        z[z == 1] += (x * (1 - x) / 4)[z == 1]
        return points

    space = box.curved_boundary(project=project)
    volume = 1 + 1 / 24
    assert space.measures.sum() == pytest.approx(volume)
    assert space.mass().sum() == pytest.approx(volume)
    x = space.points[:, 0]
    assert x @ (space.stiffness() @ x) == pytest.approx(volume)
    area = 3 + 2 * volume + 0.5 * (np.sqrt(1 + 1 / 16) + 4 * np.arcsinh(0.25))
    assert space.boundary_mass().sum() == pytest.approx(area)
    np.testing.assert_allclose(space.boundary_mass().sum(), space.boundary_measures.sum())
    with pytest.raises(ValueError):
        box.curved_boundary(project=lambda v: v * 0)


@pytest.mark.parametrize("dimension", [2, 3])
def test_multigrid(dimension):
    """Check P1 refinement transfers and compare against assembled LDLT."""
    coarse = fem.rectangle_mesh(size=(1, 2), shape=(4, 4)) if dimension == 2 else fem.box_mesh(size=(1, 2, 1), shape=(3, 3, 3))
    hierarchy = fem.GeometricMultigrid(coarse=coarse, levels=4, reaction=0.1, boundary=0.25)
    load = np.random.default_rng(42).standard_normal(len(hierarchy.space.points))
    matrix = hierarchy.space.assembly_plan().assemble(reaction=0.1, boundary=0.25)
    solution = hierarchy.solve(rhs=load)
    assert np.linalg.norm(matrix @ solution - load) <= 1e-9 * np.linalg.norm(load)
    np.testing.assert_allclose(solution, matrix.solve(rhs=load), rtol=1e-7, atol=1e-7)


def test_parallel_matrix_free():
    """Check both scatter partitions against the assembled nonuniform form."""
    mesh = fem.box_mesh(size=(1, 2, 1), shape=(17, 17, 17))
    coefficients = dict(diffusion=np.linspace(0.5, 2, len(mesh.cells)), reaction=2, boundary=0.5)
    op = mesh.matrix_free(**coefficients, workers=2)
    matrix = mesh.assembly_plan(workers=2).assemble(**coefficients)
    vector = np.linspace(0, 1, len(mesh.points))
    np.testing.assert_allclose(op @ vector, matrix @ vector, atol=1e-14)
    np.testing.assert_allclose(op.diagonal(), np.array([matrix[i, i] for i in range(len(vector))]))
    heat = fem.ThermalSolver(mesh=mesh, conductivity=2, workers=2)
    heat.set_temperature(boundary="x_min", temperature=1)
    for flux in (2, 4):
        heat.set_neumann(boundary="x_max", flux=flux)
        field = heat.solve(matrix_free=True, reuse=True)
        np.testing.assert_allclose(field.values, 1 + flux * mesh.points[:, 0] / 2, atol=1e-8)


@pytest.mark.parametrize("method", ["cg", "ldlt"])
def test_static_solid_backends(method):
    """Match thermal and pressure loads on a heterogeneous clamped bar."""
    mesh = fem.box_mesh(size=(2, 1, 1), shape=(6, 4, 4))
    material = dict(space=mesh, young=np.linspace(1e9, 2e9, len(mesh.cells)), poisson=0.3, clamp="x_min")
    load = dict(temperature_change=25, expansion=1e-5, tractions={"x_max": [1e6, 0, 0]})
    reference = fem.ElasticSolid(**material).solve(**load)
    field = fem.ElasticSolid(**material, method=method, workers=2).solve(**load)
    np.testing.assert_allclose(field.displacement, reference.displacement, atol=1e-11)
    np.testing.assert_allclose(field.stress, reference.stress, atol=0.02)


def test_block_lower():
    """The lower triangular preconditioner solves a feedforward pair in one step."""
    matrix = fem.SparseMatrix.from_coo(size=3, rows=[0, 1, 2, 2, 2], columns=[0, 1, 0, 1, 2], values=[1, 2, -3, 4, 5])
    solver = matrix.factorize(method="gmres", preconditioner="block_lower", blocks=[2, 1])
    load = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(matrix @ solver.solve(rhs=load), load)
    assert solver.iterations == (1,)


def test_out_of_core(tmp_path):
    """Compare disk-backed sweep fields to independent port solves."""
    mesh = fem.box_mesh(size=(0.2, 0.2, 1), shape=(3, 3, 8))
    waves = [1.0, 1.2]
    sweep = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=waves, field_directory=tmp_path / "fields")
    for wavelength, result in zip(waves, sweep):
        ref = fem.solve_maxwell_3d(mesh=mesh, wavelength=wavelength)
        assert isinstance(result.electric, np.memmap)
        assert not result.electric.flags.writeable
        np.testing.assert_allclose(result.electric, ref.electric, atol=1e-10)
        np.testing.assert_allclose(result.magnetic, ref.magnetic, atol=1e-10)


def test_sphere_sizing_convergence():
    """Tighten the chord target and compare fitted volumes to a sphere."""
    sample = fem.Sample(size=(1, 1, 1))
    sample.add_sphere(name="ball", center=(0.5, 0.5, 0.5), radius=0.3)
    exact = 4 * np.pi * 0.3**3 / 3
    errors = []
    for chord in (0.01, 0.004, 0.002):
        sample.feature_sizing(chord_error=chord)
        mesh = sample.mesh(resolution=0.2, optimize=2)
        errors.append(abs(mesh.measures[mesh.cell_labels == 1].sum() / exact - 1))
        if chord == 0.004:
            original = sample.mesh(resolution=0.2)
            assert mesh.cell_quality.min() > original.cell_quality.min()
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.01


def test_peak_weights():
    """Check dual variation against a dense unit point-load solution."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    heat = fem.ThermalSolver(mesh=mesh, conductivity=1)
    heat.set_temperature(boundary="x_min", temperature=300)
    free = np.flatnonzero(mesh.points[:, 0] > 0)
    node = free[-1]
    matrix = mesh.stiffness()
    stiffness = np.array([[matrix[i, j] for j in free] for i in free])
    dual = np.zeros(len(mesh.points))
    dual[free] = np.linalg.solve(stiffness, (free == node).astype(float))
    variation = np.ptp(dual[mesh.cells], axis=1)
    np.testing.assert_allclose(heat.goal_weights(nodes=[node]), variation / variation.max(), atol=1e-7)


def test_sphere_gap():
    """Concentrate nodes at an off-axis sphere gap and conserve total volume."""
    sample = fem.Sample(size=(3, 2, 2))
    direction = np.array([0.8, 0.6, 0])
    midpoint = np.array([1.5, 1, 1])
    for name, radius, sign in [("A", 0.45, -1), ("B", 0.35, 1)]:
        sample.add_sphere(name=name, center=midpoint + sign * (radius + 0.05) * direction, radius=radius)
    counts = []
    for intervals in (1, 2, 3):
        sample.feature_sizing(intervals=intervals)
        mesh = sample.mesh(resolution=0.35)
        counts.append(np.count_nonzero(np.linalg.norm(mesh.points - midpoint, axis=1) < 0.15))
        assert mesh.measures.sum() == pytest.approx(12)
        assert np.allclose(np.max(abs(mesh.points[mesh.boundary_facets] - midpoint) / midpoint, axis=2), 1)
    assert counts[0] < counts[1] < counts[2]
