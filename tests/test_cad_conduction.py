"""Analytic heat paths and disconnected assemblies."""

import numpy as np
import pytest
from OptiFEM import CAD
from OptiFEM.cad_conduction import solve_cad_conduction
from OptiFEM.cad_verification import fit_imported_cad
from OptiFEM.meshes import box_mesh
from OptiFEM.space import FunctionSpace


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("scale", [1e-6, 1.0])
def test_slab(axis, scale):
    size = np.array([2.0, 3.0, 5.0]) * scale
    mesh = box_mesh(size=size, shape=(5, 4, 3))
    result = solve_cad_conduction(mesh=mesh, axis=axis, start=350, end=300, conductivity={"background": 6.0})
    np.testing.assert_allclose(result.values, 350 - 50 * mesh.points[:, axis] / size[axis])
    assert result.heat_W == pytest.approx(300 * np.prod(size) / size[axis] ** 2)
    assert result.imbalance < 1e-12
    assert not result.values.flags.writeable


def cube():
    return box_mesh(size=[1] * 3, shape=(2, 2, 2))


def test_parallel_and_floating():
    mesh = cube()

    def pair(offset):
        return FunctionSpace(points=np.vstack([mesh.points, mesh.points + offset]), cells=np.vstack([mesh.cells, mesh.cells + 8]))

    parallel = solve_cad_conduction(mesh=pair([2, 0, 0]), conductivity=1)
    assert parallel.heat_W == pytest.approx(20)
    assert parallel.active_nodes == (8, 8)
    with pytest.raises(ValueError, match="both end"):
        solve_cad_conduction(mesh=pair([2, 0, 0.2]), conductivity=1)


@pytest.mark.parametrize("offset", [[1, 1, 1], [1, 1, 0]])
def test_point_or_edge(offset):
    m = cube()
    p, ids = np.unique(np.vstack([m.points, m.points + offset]), axis=0, return_inverse=True)
    mesh = FunctionSpace(points=p, cells=ids.ravel()[np.vstack([m.cells, m.cells + 8])])
    with pytest.raises(ValueError, match="point or edge"):
        solve_cad_conduction(mesh=mesh, conductivity=1)


def test_point_terminal():
    mesh = FunctionSpace(points=np.vstack([np.zeros(3), np.eye(3)]), cells=[[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="planar"):
        solve_cad_conduction(mesh=mesh, conductivity=1)


@pytest.mark.parametrize("params", [dict(axis=True), dict(axis=-1), dict(end=300), dict(start=-1), dict(end=np.nan), dict(conductivity={}), dict(conductivity=np.inf), dict(conductivity=0), dict(conductivity=False)])
def test_bad_input(params):
    with pytest.raises(ValueError):
        solve_cad_conduction(mesh=cube(), **{"conductivity": 1, **params})


def test_series_step(tmp_path):
    pytest.importorskip("gmsh")
    path = tmp_path / "layers.step"
    with CAD(unit=0.001) as cad:
        for i in range(2):
            cad.occ.addBox(0, 0, i, 1, 1, 1)
        cad.export_step(path=path)
    mesh = fit_imported_cad(path=path, part_names=["A", "B"], contacts=[("A", "B")], spacing=0.0003, curvature=16, max_passes=1).result.space
    result = solve_cad_conduction(mesh=mesh, conductivity={"A": 400.0, "B": 0.04})
    assert result.resistance_K_W == pytest.approx(1000 * (1 / 400 + 1 / 0.04), rel=1e-8)
