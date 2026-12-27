"""Geometry, material labels and diffusion on native tetrahedra."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import _native


def test_layers_and_inclusion() -> None:
    """Check shifted interfaces, material precedence and a manufactured solution."""
    sample = fem.Sample(size=(2, 2, 2), origin=(-1, -1, 1))
    sample.add_layer(name="thin", thickness=0.1)
    sample.add_layer(name="bulk", thickness=0.9)
    sample.add_box(name="insert", origin=(-0.5, -0.5, 1.5), size=(1, 1, 1))
    space = sample.mesh(resolution=0.6)
    assert space.region_names == ("background", "thin", "bulk", "insert")
    assert not space.cell_labels.flags.writeable
    np.testing.assert_allclose(np.bincount(space.cell_labels, weights=space.measures), [3.5, 0.4, 3.1, 1])
    absorption = np.array([1, 2, 3, 4])[space.cell_labels]
    solution = fem.solve_diffusion(space=space, diffusion=1, absorption=absorption, leakage=0, volume_source=2 * absorption)
    np.testing.assert_allclose(solution, 2, atol=1e-11, rtol=0)
    sample.refine_region(name="insert", resolution=0.2)
    assert len(sample.mesh(resolution=0.6).cells) > len(space.cells)


def test_sphere_crossing_layer() -> None:
    """Check volume convergence and that every exterior triangle is on a box face."""
    sample = fem.Sample(size=(2, 2, 2))
    sample.add_layer(name="layer", thickness=1)
    sample.add_sphere(name="ball", center=(1, 1, 1), radius=0.8)
    errors = []
    for spacing in (0.2, 0.1, 0.08):
        space = sample.mesh(resolution=spacing)
        assert np.all(space.measures > 0)
        np.testing.assert_allclose(space.measures.sum(), 8)
        faces = [space.face_indices(name=f"{axis}_{bound}") for axis in "xyz" for bound in ("min", "max")]
        np.testing.assert_array_equal(np.sort(np.concatenate(faces)), np.arange(len(space.boundary_facets)))
        np.testing.assert_allclose([space.boundary_measures[face].sum() for face in faces], 4)
        volume = space.measures[space.cell_labels == 2].sum()
        errors.append(abs(volume / (4 * np.pi * 0.8**3 / 3) - 1))
    assert errors[2] < errors[1] < errors[0] < 0.02


def test_sample_validation() -> None:
    """Reject invalid inputs without advancing the layer stack."""
    sample = fem.Sample(size=(1, 1, 1))
    with pytest.raises(ValueError):
        sample.add_layer(name="deep", thickness=2)
    sample.add_layer(name="skin", thickness=0.2)
    with pytest.raises(ValueError):
        sample.add_layer(name="skin", thickness=0.1)
    with pytest.raises(ValueError):
        sample.add_sphere(name="outside", center=(0, 0, 0), radius=0.1)
    with pytest.raises(ValueError):
        sample.add_box(name="invalid", origin=(0, 0), size=(1, 1, 1))
    with pytest.raises(ValueError):
        sample.refine_region(name="unknown", resolution=0.2)
    with pytest.raises(ValueError):
        sample.mesh(resolution=0)
    with pytest.raises(ValueError):
        sample.mesh(resolution=1).face_indices(name="far")


def test_optimized_memberships():
    """Keep the overlap volume and cell-mask correspondence after flips."""

    sample = _native.Sample([2, 2, 2], [-1, -1, -1])
    sample.add_sphere("ball", [0.1, 0, 0], 0.7)
    sample.add_box("box", [0, -1, -1], [1, 2, 2])
    volumes = []
    for passes in (0, 1):
        space, masks = sample.mesh_memberships([0.3] * 3, 50000, [], workers=2, passes=passes)
        mesh = fem.FunctionSpace._from_native(space=space)
        volumes.append(np.bincount(masks, weights=mesh.measures))
        assert np.all((mesh.points[mesh.cells].mean(axis=1)[:, 0] > 0) == ((np.asarray(masks) & 2) != 0))
    np.testing.assert_allclose(*volumes, rtol=1e-12)


def test_capped_cylinder_quality_convergence():
    """Track slivers and analytical volume independently for an offset cylinder."""
    sample = _native.Sample([2] * 3, [-1] * 3)
    sample.add_footprint("core", [-0.42, -0.57, -0.31], [0.58, 0.43, 0.49], [])
    caps = [-0.31, 0.49]
    errors = []
    for intervals in (8, 12, 16):
        for passes in (0, 2):
            native, masks = sample.mesh_memberships([2 / intervals] * 3, 50000, caps, workers=2, passes=passes)
            space = fem.FunctionSpace._from_native(space=native)
            z = space.points[space.cells, 2]
            for cap in caps:
                assert not np.any((z.min(axis=1) < cap - 1e-12) & (z.max(axis=1) > cap + 1e-12))
            inside = (np.asarray(masks) == 1) & (np.abs(z.mean(axis=1) - 0.09) < 0.4)
            assert space.measures.sum() == pytest.approx(8, rel=1e-12)
            assert space.boundary_measures.sum() == pytest.approx(24, rel=1e-12)
            error = abs(space.measures[inside].sum() / (np.pi * 0.5**2 * 0.8) - 1)
            poor = np.count_nonzero(space.cell_quality < 0.1)
            if passes == 0:
                baseline_error, baseline_poor = error, poor
            else:
                assert poor < baseline_poor and error < baseline_error
                errors.append(error)
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.003


def test_prescribed_layers_and_budget():
    """Retain internal wall planes even when the cells have identical material."""
    sample = _native.Sample([1] * 3, [0] * 3)
    sample.boundary_layers("x_min", 0.015, 2, 2.0)
    mesh, _ = sample.mesh_memberships([0.25] * 3, 5000, [0.39], passes=2)
    for axis, depth in ((0, 0.015), (0, 0.045), (2, 0.39)):
        coords = mesh.points[mesh.cells, axis]
        assert not np.any((coords.min(axis=1) < depth - 1e-12) & (coords.max(axis=1) > depth + 1e-12))
    with pytest.raises(OverflowError):
        sample.mesh_memberships([0.25] * 3, 10, [0.39], passes=2)


def test_missing_region():
    """Reject silent material loss and allow a fully assigned domain."""
    model = fem.Sample(size=(1, 1, 1))
    model.add_box(name="film", origin=(0.2,) * 3, size=(0.5,) * 3)
    model.add_box(name="cover", origin=(0.2,) * 3, size=(0.5,) * 3)
    with pytest.raises(ValueError, match="film.*overlap"):
        model.mesh(resolution=0.5)
    solid = fem.Sample(size=(1, 1, 1))
    solid.add_layer(name="bulk", thickness=1)
    assert np.all(solid.mesh(resolution=0.5).cell_labels == 1)
