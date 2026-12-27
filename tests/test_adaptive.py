"""Conformity, refinement locality, data transfer and optical accuracy."""

import gc
import numpy as np
import pytest
import OptiFEM as fem


def test_local_fields_and_workers() -> None:
    """Refine the entrance without splitting remote cells on the same axis."""
    sample = fem.Sample(size=(1, 1, 1))
    sample.add_layer(name="skin", thickness=0.25)
    sample.refine_interface(name="skin", distance=0.01, resolution=0.095, transition=0.08)
    plain = sample.mesh(resolution=0.2)
    sample.refine_point(position=(0.5, 0.5, 0), radius=0.05, resolution=0.02, transition=0.12)
    mesh = sample.mesh(resolution=0.2)
    parallel = sample.mesh(resolution=0.2, workers=3)
    np.testing.assert_array_equal(mesh.points, parallel.points)
    np.testing.assert_array_equal(mesh.cells, parallel.cells)
    assert len(mesh.cells) > len(plain.cells)
    for space in (mesh, plain):
        assert space.measures.sum() == pytest.approx(1)
        assert space.boundary_measures.sum() == pytest.approx(6)
    np.testing.assert_array_equal(mesh.points[mesh.points[:, 2] > 0.75], plain.points[plain.points[:, 2] > 0.75])
    with pytest.raises(ValueError):
        sample.mesh(resolution=1, workers=0)


def test_refine_preserves_measures() -> None:
    """Check all parent cells and facets after a multi-edge split."""
    sample = fem.Sample(size=(2, 2, 2))
    sample.add_layer(name="surface", thickness=0.25)
    sample.add_sphere(name="ball", center=(0.75, 1, 1), radius=0.45)
    space = sample.mesh(resolution=0.4)
    child = space.refine(marked=np.arange(len(space.cells))[::-7])
    np.testing.assert_allclose(np.bincount(child.parent_cells, weights=child.measures), space.measures, rtol=1e-8)
    np.testing.assert_allclose(np.bincount(child.parent_facets, weights=child.boundary_measures), space.boundary_measures)
    np.testing.assert_array_equal(child.cell_labels, space.cell_labels[child.parent_cells])
    assert child.region_names == space.region_names
    improved = space.optimized(passes=2)
    assert improved.quality_report()["minimum"] >= space.quality_report()["minimum"] - 1e-10
    assert improved.quality_report()["poor"] <= space.quality_report()["poor"]
    np.testing.assert_allclose(
        np.bincount(improved.cell_labels, weights=improved.measures),
        np.bincount(space.cell_labels, weights=space.measures),
    )
    assert improved.boundary_measures.sum() == pytest.approx(24)
    parents = child.parent_cells
    del child
    gc.collect()
    assert parents.base is not None and not parents.flags.writeable
    assert parents.max() == len(space.cells) - 1
    for invalid in ([-1], [2**40], [0.5], [True], [[0]]):
        with pytest.raises(ValueError):
            space.refine(marked=invalid)


def test_adaptive_slab() -> None:
    """Reduce relative nodal error for a unit slab with unit incident flux."""
    space = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    source = np.zeros(len(space.boundary_facets))
    source[space.face_indices(name="z_min")] = 1
    absorption = np.ones(len(space.cells))
    solver = fem.DiffusionSolver(space=space, diffusion=0.1, absorption=absorption, leakage=0)
    absorption[:] = 10
    errors = []
    for steps in (1, 3, 6):
        result = solver.solve_adaptive(boundary_source=source, max_iterations=steps, tolerance=1e-6)
        assert not result.converged
        z = result.space.points[:, 2]
        exact = np.cosh(np.sqrt(10) * (1 - z)) * np.sqrt(10) / np.sinh(np.sqrt(10))
        errors.append(np.linalg.norm(exact - result.field) / np.linalg.norm(exact))
        assert (result.space.mass() @ result.field).sum() == pytest.approx(1)
    assert errors[2] < errors[1] < errors[0] and errors[2] < 0.02
    assert result.estimates[-1] < result.estimates[0]
    constant = solver.solve_adaptive(volume_source=2)
    assert constant.converged and len(constant.estimates) == 1
    np.testing.assert_allclose(constant.field, 2)
    with pytest.raises(ValueError):
        solver.solve_adaptive(boundary_source=source, max_iterations=0)


def test_adaptive_fiber() -> None:
    """Check the LP01 index against the independent step-index reference."""
    mesh = fem.fiber_mesh(core_radius=4.1e-6, outer_radius=32.8e-6, resolution=4)
    index = np.where(np.linalg.norm(mesh.points, axis=1)[mesh.cells].max(axis=1) <= 4.10001e-6, 1.450794341054928, 1.444023621703261)
    result = fem.solve_mode_adaptive(space=mesh, wavelength=1.55e-6, refractive_index=index, max_iterations=5)
    errors = np.abs(np.asarray(result.effective_indices) - 1.447490504877299)
    assert errors[-1] < errors[0] / 2
    assert result.estimates[-1] < result.estimates[0]
    assert result.field @ (result.space.mass() @ result.field) == pytest.approx(1)
    with pytest.raises(ValueError):
        mesh.quadratic().refine(marked=[0])


def test_flux_tensor():
    """Choose the normal to a shared oblique facet and ignore constant flux."""
    points = np.array([[0, 0, 0], [1, 1, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0]], float)
    settings = dict(points=points, cells=[[0, 1, 2, 3], [0, 1, 2, 4]], marked=[1, 0])
    metric = fem.flux_metric(**settings, flux=[[0, 1, 0], [1, 0, 0]])
    np.testing.assert_allclose(metric[0], np.eye(3) + 1.5 * np.outer([1, -1, 0], [1, -1, 0]))
    np.testing.assert_allclose(metric[0], metric[1])
    flat = fem.flux_metric(**settings, flux=[[0, 1, 0], [0, 1, 0]])
    np.testing.assert_array_equal(flat[0], np.eye(3))
    with pytest.raises(ValueError):
        fem.flux_metric(**settings, flux=[[np.nan, 1, 0], [0, 1, 0]])


def test_unstructured_guide():
    """Keep distinct disks, recover area, and resolve shorter optical lengths."""
    guide = fem.Waveguide(size=[3e-6, 2e-6], background=1.0)
    for sign in (-1, 1):
        guide.add_circle(name=str(sign), radius=0.42e-6, position=(sign * 0.5e-6, 0), material=2.0)
    errors = []
    for level in (16, 32, 64):
        section = guide.mesh(resolution=level, unstructured=True)
        assert set(section.labels) == {0, 1, 2}
        assert section.space.measures.sum() == pytest.approx(6e-12, abs=1e-24)
        errors.append(abs(section.space.measures[section.labels == 1].sum() / (np.pi * (0.42e-6) ** 2) - 1))
    assert errors[0] > errors[1] > errors[2] and errors[2] < 0.003
    coarse = guide.mesh(resolution=12, unstructured=True, mesh_wavelength=2e-6)
    fine = guide.mesh(resolution=12, unstructured=True, mesh_wavelength=1e-6)
    assert len(fine.labels) > len(coarse.labels)
    with pytest.raises(ValueError, match="budget"):
        guide.mesh(resolution=64, unstructured=True, max_triangles=100)
