"""Independent interpolation and material checks for spatial adaptation."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.spatial_metric import hessian_metric, refine_spatial
from OptiFEM.meshes import from_tetrahedra
from OptiFEM.core.tetrahedra import TetrahedralMesh


def test_oblique_quadratic():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    axis = np.array([1.0, -1.0, 0.0]) / np.sqrt(2)
    field = hessian_metric(hessian=lambda x, l: 2 * np.outer(axis, axis), max_spacing=2.0, atol=0.02)
    step = refine_spatial(mesh=mesh, field=field, max_cells=4000, intersections=False, nodal=mesh.points @ axis)
    fine = step.space
    assert not step.intersections_checked and len(fine.cells) > len(mesh.cells)
    np.testing.assert_allclose(step.nodal, fine.points @ axis, atol=1e-15)
    np.testing.assert_allclose(np.bincount(step.parent, weights=fine.measures), mesh.measures)
    for coords in [mesh.points[mesh.cells], fine.points[fine.cells]]:
        x = coords @ axis
        err = abs(np.mean(x, axis=1) ** 2 - np.mean(x * x, axis=1)).max()
        if len(x) == len(mesh.cells):
            assert err > 0.02
        else:
            assert err <= 0.02
    assert refine_spatial(mesh=fine, field=field, max_cells=4000, intersections=False).space is fine


def test_two_materials():
    source = TetrahedralMesh(points=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1]], cells=[[0, 1, 2, 3], [1, 0, 2, 4]], labels=[1, 2], names=("background", "a", "b"))
    mesh = from_tetrahedra(mesh=source)

    def metric(x, l):
        return np.eye(3) * np.where(l == 1, 0.75, 0.1)[:, None, None]

    step = refine_spatial(mesh=mesh, field=metric, max_cells=40)
    assert step.intersections_checked
    assert step.space.region_names == source.names
    np.testing.assert_array_equal(step.space.cell_labels, source.labels[step.parent])
    assert len(step.parent) > 2


def test_invalid():
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(2, 2, 2))
    for h in (np.ones((2, 2)), np.triu(np.ones((3, 3))), np.full((3, 3), np.nan)):
        field = hessian_metric(hessian=lambda x, l, h=h: h, max_spacing=2, atol=0.1)
        with pytest.raises(ValueError, match="Hessian"):
            refine_spatial(mesh=mesh, field=field, max_cells=100, intersections=False)
    with pytest.raises(ValueError, match="tolerance"):
        hessian_metric(hessian=lambda x, l: np.eye(3), atol=-1, max_spacing=1)
    with pytest.raises(ValueError, match="linear tetrahedra"):
        refine_spatial(mesh=fem.rectangle_mesh(size=(1, 1), shape=(2, 2)), field=field, max_cells=100)
