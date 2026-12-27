"""Regression cases for geometry, optical materials and vector workflows."""

import gc
import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import _native


def test_materials():
    """Compare reference indices, complex interpolation and strict range checks."""
    np.testing.assert_allclose(fem.material_library["silica"](wavelength=1550e-9), 1.444023621703261, rtol=1e-12)
    np.testing.assert_allclose(fem.material_library["N-BK7"](wavelength=587.6e-9), 1.5168, atol=1e-5)
    table = fem.Material.tabulated(wavelengths=[1e-6, 2e-6], indices=[1.6 + 0.01j, 1.4 + 0.03j])
    np.testing.assert_allclose(table(wavelength=1.5e-6), 1.5 + 0.02j)
    for model in [table, fem.material_library["silica"]]:
        with pytest.raises(ValueError):
            model(wavelength=100e-9)
    with pytest.raises(ValueError):
        fem.Material.tabulated(wavelengths=[1, 1], indices=[1, 2])
    with pytest.raises(ValueError):
        fem.Material.sellmeier(strengths=[1], resonances=[-1], bounds=(1, 2))
    with pytest.raises(ValueError):
        fem.Material(index=np.nan)


def test_geometry():
    """Integrate off-center rectangles and check overlap precedence and mesh closure."""
    guide = fem.Waveguide(size=(5e-6, 3e-6), background=1, resolution=8)
    guide.add_rectangle(name="core", width=1.3e-6, height=0.7e-6, position=(0.3e-6, 0), material=2)
    guide.add_rectangle(name="slot", width=0.3e-6, height=0.2e-6, position=(0.3e-6, 0), material=1.5)
    mesh = guide.mesh()
    assert mesh.names == ("background", "core", "slot")
    np.testing.assert_allclose(np.bincount(mesh.labels, weights=mesh.space.measures) * 1e12, [14.09, 0.85, 0.06])
    np.testing.assert_allclose(mesh.refractive_index(wavelength=1e-6), np.array([1, 2, 1.5])[mesh.labels])
    with pytest.raises(ValueError):
        guide.add_circle(name="slot", radius=1, material=1)
    with pytest.raises(ValueError):
        guide.mesh(resolution=1)
    guide.add_polygon(name="prism", vertices=np.array([[-1, -1], [1, -1], [0, 1]]) * 1e-6, material=1.6)
    prism = guide.mesh(resolution=20)
    np.testing.assert_allclose(prism.space.measures[prism.labels == 3].sum() * 1e12, 2, rtol=0.02)
    with pytest.raises(ValueError):
        guide.add_polygon(name="line", vertices=[[0, 0], [1, 1], [2, 2]], material=2)


def test_curved_regions():
    """Check area convergence and detect nonconforming interior edges by perimeter."""
    guide = fem.Waveguide(size=(6e-6, 4e-6), background="vacuum")
    guide.add_ellipse(name="ellipse", radii=(2e-6, 1.5e-6), material=1.8)
    guide.add_circle(name="hole", radius=0.5e-6, material=1)
    errors = []
    for level in [12, 48]:
        mesh = guide.mesh(resolution=level)
        np.testing.assert_allclose(mesh.space.measures.sum(), 24e-12, rtol=1e-12, atol=0)
        np.testing.assert_allclose(mesh.space.boundary_measures.sum(), 20e-6, rtol=1e-12, atol=0)
        areas = np.bincount(mesh.labels, weights=mesh.space.measures) * 1e12
        errors.append(np.max(abs(areas[1:] - np.pi * np.array([2.75, 0.25]))))
    assert errors[1] < errors[0] and errors[1] < 0.03


@pytest.mark.parametrize("order", [1, 2])
def test_native_plan(order):
    """Check copied topology, strided complex tensors and shape failures."""
    space = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(8, 4))
    n = len(space.cells)
    plan = _native.MaxwellPlan(space._space, order)
    del space
    gc.collect()
    material = np.ones((n, 6), dtype=complex)[:, ::-2]
    first, second = plan.assemble(4e6, material, material)
    assert first is not second
    with pytest.raises(ValueError):
        plan.assemble(4e6, material[:, :2], material)
    with pytest.raises(ValueError):
        plan.fields(4e6, material, np.ones(1), np.ones((1, 1)))
    fields = plan.fields(4e6, material, np.ones(1), np.ones((plan.size, 1)))
    del plan
    gc.collect()
    assert np.isfinite(fields[0]).all() and np.any(fields[1])


def test_arnoldi():
    """Compare two complex eigenvalues with the independent block iteration."""
    pytest.importorskip("scipy")
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(10, 5))
    solver = fem.MaxwellSolver(space=mesh, order=2)
    settings = dict(wavelength=1.55e-6, refractive_index=1 + 0.003j, target_index=0.92, count=2, pml_thickness=(0.23e-6, 0.15e-6))
    reference = solver.solve(**settings)
    result = solver.solve(**settings, eigensolver="arnoldi", subspace_size=16)
    np.testing.assert_allclose(result.effective_indices, reference.effective_indices, rtol=1e-8)
    assert result.residuals.max() < 1e-8
    for extra in [dict(eigensolver="invalid"), dict(subspace_size=1), dict(count=solver._plan.size + 1)]:
        with pytest.raises(ValueError):
            solver.solve(**(settings | extra))


def test_parallel_studies():
    """Compare parallel and serial dispersion and check a known TE10 limit."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=lambda wave: 1 + wave * 1e3, resolution=12)
    grid = np.array([1.51, 1.53, 1.55]) * 1e-6
    sweep = guide.sweep(wavelengths=grid, target_index=0.92, workers=2)
    serial = fem.parameter_sweep(solve=guide.solve, cases=[dict(wavelength=w, target_index=0.92) for w in grid], workers=1)
    for first, second in zip(sweep, serial):
        np.testing.assert_allclose(first.effective_indices, second.effective_indices, rtol=1e-10)
    assert sweep[0].space is sweep[-1].space
    study = guide.convergence_study(resolutions=[4, 8, 16], wavelength=grid[-1], target_index=0.92, workers=2)
    assert study.changes.shape == (6, 1) and np.isnan(study.changes[[0, 3]]).all()
    assert study.changes[-1] < study.changes[-2] and np.all(study.seconds > 0)
    assert "Triangles" in study.summary()
    expected = np.sqrt((1 + grid[-1] * 1e3) ** 2 - (grid[-1] / 4e-6) ** 2)
    np.testing.assert_allclose(study.effective_indices[-1], expected, atol=1e-8, rtol=0)
    with pytest.raises(ValueError):
        guide.convergence_study(resolutions=[4, 2])


def test_explorer():
    """Check the displayed triangle values, selector and study traces."""
    pytest.importorskip("plotly")
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=8)
    modes = guide.solve(wavelength=1.55e-6, target_index=0.92)
    figure = modes.plot(component="Ey", part="real", show_edges=True)
    np.testing.assert_allclose(figure.data[0].intensity, modes.electric[:, 1, 0].real)
    assert figure.data[0].intensitymode == "cell"
    assert len(figure.layout.updatemenus[0].buttons) == 9
    assert np.isfinite(modes.plot(component="polarization", log_scale=True).data[0].intensity).all()
    assert len(guide.convergence_study(resolutions=[4, 8], wavelength=1.55e-6, target_index=0.92).plot().data) == 4
    with pytest.raises(ValueError):
        modes.plot(component="invalid")


def test_region_refinement():
    """Halve target spacing inside each projected span and conserve total area."""
    guide = fem.Waveguide(size=(4e-6, 4e-6), background=1.44, resolution=8)
    guide.add_rectangle(name="core", width=1e-6, height=1e-6, material=1.5)
    base = guide.mesh()
    refined = guide.mesh(region_refinement={"core": 2})
    assert len(refined.space.cells) == 200
    assert len(base.space.cells) == 128
    np.testing.assert_allclose(refined.space.measures.sum(), 16e-12, rtol=1e-12)
    np.testing.assert_allclose(refined.space.measures[refined.labels == 1].sum(), 1e-12, rtol=1e-12)
    for invalid in ({"core": 5}, {"core": True}, {"other": 2}):
        with pytest.raises(ValueError, match="refinement"):
            guide.mesh(region_refinement=invalid)
    with pytest.raises(ValueError, match="triangles"):
        guide.mesh(region_refinement={"core": 2}, max_triangles=199)


def test_fitted_ellipse():
    """Converge to an offset ellipse while preserving domain area."""
    guide = fem.Waveguide(size=(5e-6, 3e-6), background=1)
    guide.add_ellipse(name="core", radii=(1.1e-6, 0.7e-6), position=(0.2e-6, -0.3e-6), material=1.5)
    errors = []
    for resolution in (16, 32, 64):
        section = guide.mesh(resolution=resolution, fit_interfaces=True)
        cells = section.space.cells
        vertices = np.intersect1d(cells[section.labels == 0], cells[section.labels == 1])
        coordinates = section.space.points[vertices] * 1e6
        np.testing.assert_allclose(np.linalg.norm((coordinates - [0.2, -0.3]) / [1.1, 0.7], axis=1), 1, atol=1e-11, rtol=0)
        np.testing.assert_allclose(section.space.measures.sum(), 15e-12, atol=0, rtol=1e-12)
        errors.append(abs(section.space.measures[section.labels == 1].sum() / (np.pi * 0.77e-12) - 1))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.002


def test_strip_bisection():
    """Split only selected intervals, conserve area and enforce allocation limits."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=fem.Material(index=1.5), resolution=8)
    seeds = ([-0.9e-6, -0.85e-6], [-0.4e-6, 0.4e-6])
    space = guide.mesh(refinement_seeds=seeds).space
    assert len(space.cells) == 2 * 9 * 6
    assert np.isclose(space.measures.sum(), 2e-12, rtol=1e-12, atol=0)
    assert np.isclose(np.unique(space.points[:, 0])[1], -0.875e-6, atol=1e-18)
    with pytest.raises(ValueError, match="triangles"):
        guide.mesh(refinement_seeds=seeds, max_triangles=100)
    with pytest.raises(ValueError, match="domain"):
        guide.mesh(refinement_seeds=([np.nan], []))


def test_planar_quality_repair():
    """Improve an offset disk while preserving interface edges, area and budget."""
    guide = fem.Waveguide(size=(2e-6, 2e-6), background=1, resolution=48)
    guide.add_circle(name="disk", radius=0.5e-6, position=(0.08e-6, -0.07e-6), material=2)
    raw = guide.mesh(fit_interfaces=True)
    clean = guide.mesh(fit_interfaces=True, quality_passes=2, max_triangles=len(raw.labels))
    assert np.count_nonzero(clean.space.cell_quality < 0.1) < np.count_nonzero(raw.space.cell_quality < 0.1) / 2
    assert clean.space.cell_quality.min() > raw.space.cell_quality.min()
    np.testing.assert_array_equal(clean.labels, raw.labels)
    np.testing.assert_array_equal(clean.space.cell_labels, clean.labels)
    np.testing.assert_allclose(np.bincount(clean.labels, weights=clean.space.measures), np.bincount(raw.labels, weights=raw.space.measures), atol=0, rtol=1e-12)
    edges = []
    for section in (raw, clean):
        cells = section.space.cells
        interface = np.intersect1d(cells[section.labels == 0], cells[section.labels == 1])
        np.testing.assert_array_equal(section.space.points[interface], raw.space.points[interface])
        sides = np.sort(np.stack((cells, np.roll(cells, 1, axis=1)), axis=2), axis=2)
        edges.append(set(map(tuple, sides[np.isin(sides, interface).all(axis=2)])))
    assert edges[0] == edges[1]
    for invalid in (-1, True, 1.5, 9):
        with pytest.raises(ValueError, match="quality passes"):
            guide.mesh(quality_passes=invalid)


def test_diagonal_exchange():
    """Improve a skew quadrilateral even when every vertex is fixed."""
    mesh = fem.FunctionSpace(points=[[0, 0], [1, 0], [1, 1], [0, 0.25]], cells=[[0, 1, 2], [0, 2, 3]])
    improved = mesh.optimized()
    assert improved.cell_quality.min() > mesh.cell_quality.min()
    np.testing.assert_array_equal(improved.points, mesh.points)
    assert improved.measures.sum() == pytest.approx(0.625)
