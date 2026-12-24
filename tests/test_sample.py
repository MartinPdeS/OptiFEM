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
