"""Analytical spatial P2 identities and diffusion on affine tetrahedra."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("reverse", [False, True])
def test_integrals(*, reverse: bool) -> None:
    """Integrate x⁴ and the squared gradient of x² on a unit cube."""
    grid = fem.box_mesh(size=(1, 1, 1), shape=(2, 2, 2))
    cells = grid.cells[:, ::-1] if reverse else grid.cells
    space = fem.FunctionSpace(points=grid.points, cells=cells).quadratic()
    assert space.order == 2
    assert space.points.shape == (27, 3)
    assert space.cells.shape == (6, 10)
    assert space.boundary_facets.shape == (12, 6)
    assert not space.cells.flags.writeable
    polynomial = space.points[:, 0] ** 2
    assert polynomial @ space.mass() @ polynomial == pytest.approx(1 / 5, abs=1e-13)
    assert polynomial @ space.stiffness() @ polynomial == pytest.approx(4 / 3, abs=1e-13)
    assert polynomial @ space.boundary_mass() @ polynomial == pytest.approx(9 / 5, abs=1e-13)
    np.testing.assert_allclose(space.stiffness().sum(axis=1), 0, atol=1e-13)
    for axis in "xyz":
        for bound in ("min", "max"):
            face = space.face_indices(name=f"{axis}_{bound}")
            assert space.boundary_measures[face].sum() == pytest.approx(1)
    for nodes, corners, edges in (
        (space.cells, 4, [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]),
        (space.boundary_facets, 3, [(0, 1), (1, 2), (2, 0)]),
    ):
        for index, (left, right) in enumerate(edges):
            expected = (space.points[nodes[:, left]] + space.points[nodes[:, right]]) / 2
            np.testing.assert_allclose(space.points[nodes[:, corners + index]], expected)


def test_labeled_tetrahedra() -> None:
    """Preserve material and facet order when adding shared edge nodes."""
    sample = fem.Sample(size=(1, 2, 3))
    sample.add_layer(name="top", thickness=0.25)
    sample.add_box(name="insert", origin=(0.2, 0.2, 0.5), size=(0.6, 0.6, 1))
    first = sample.mesh(resolution=0.5)
    second = sample.mesh(resolution=0.5, order=2)
    np.testing.assert_allclose(second.cell_quality, first.cell_quality)
    assert second.region_names == first.region_names
    np.testing.assert_array_equal(second.cell_labels, first.cell_labels)
    np.testing.assert_array_equal(second.cells[:, :4], first.cells)
    np.testing.assert_array_equal(second.boundary_facets[:, :3], first.boundary_facets)
    np.testing.assert_allclose(second.measures, first.measures)
    np.testing.assert_allclose(second.boundary_measures, first.boundary_measures)


def test_manufactured_quadratic_solution() -> None:
    """Reproduce u=1+z-z² with q=2 and homogeneous Robin end faces."""
    mesh = fem.box_mesh(size=(0.75, 1.3, 1), shape=(3, 4, 5), order=2)
    leakage = np.zeros(len(mesh.boundary_facets))
    for name in ("z_min", "z_max"):
        leakage[mesh.face_indices(name=name)] = 1
    field = fem.solve_diffusion(space=mesh, diffusion=1, absorption=0, leakage=leakage, volume_source=2)
    z = mesh.points[:, 2]
    np.testing.assert_allclose(field, 1 + z - z * z, rtol=0, atol=2e-12)


def test_invalid_tetrahedra() -> None:
    """Reject incompatible midpoint data and unsupported enrichment."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(2, 2, 2), order=2)
    points = mesh.points.copy()
    points[mesh.cells[0, 4], 0] += 0.01
    with pytest.raises(ValueError, match="midpoint"):
        fem.FunctionSpace(points=points, cells=mesh.cells)
    nodes = mesh.cells.copy()
    points = np.vstack([mesh.points, mesh.points[nodes[0, 7]]])
    nodes[0, 7] = len(points) - 1
    with pytest.raises(ValueError, match="connectivity"):
        fem.FunctionSpace(points=points, cells=nodes)
    with pytest.raises(ValueError):
        mesh.quadratic()
    with pytest.raises(ValueError):
        fem.box_mesh(size=(1, 1, 1), shape=(2, 2, 2), order=3)
    with pytest.raises(ValueError):
        fem.Sample(size=(1, 1, 1)).mesh(resolution=1, order=True)
    with pytest.raises(ValueError, match="linear tetrahedra"):
        fem.DiffusionSolver(space=mesh, diffusion=1, absorption=1, leakage=0).solve_adaptive(volume_source=1)
