"""Numerical checks for optional interactive views."""

import numpy as np
import pytest
from OptiFEM import box_mesh, fiber_mesh

pytest.importorskip("plotly")
from OptiFEM.plotting import grid_figure, mesh_figure, mode_figure


@pytest.mark.parametrize("order", [1, 2])
def test_surface_nodes(*, order: int) -> None:
    """Preserve boundary connectivity, original nodal fields and depth in mm."""
    space = box_mesh(size=(1e-3, 2e-3, 4e-3), shape=(3, 3, 4), order=order)
    values = space.points[:, 2] * 1e3
    surface, edges, markers = mesh_figure(space=space, values=values, horizontal=True).data
    assert len(surface.i) == len(space.boundary_facets) * order**2
    indices = np.unique(np.concatenate([surface.i, surface.j, surface.k]))
    np.testing.assert_array_equal(indices, np.unique(space.boundary_facets))
    np.testing.assert_allclose(surface.x, values)
    np.testing.assert_allclose(surface.intensity, values)
    corners = np.unique(space.boundary_facets[:, :3])
    assert markers.mode == "markers"
    endpoints = np.column_stack((edges.x, edges.y, edges.z)).reshape(-1, 3, 3)[:, :2]
    positions = np.column_stack((markers.x, markers.y, markers.z))
    assert len(positions) == len(corners)
    assert len(np.unique(positions, axis=0)) == len(corners)
    assert set(map(tuple, positions)) <= set(map(tuple, endpoints.reshape(-1, 3)))
    assert np.isnan(edges.x[2::3]).all()
    with pytest.raises(ValueError):
        mesh_figure(space=space, values=values * 1j)


def test_signed_field() -> None:
    """Check that the two lobes keep opposite signs after sampling."""
    space = fiber_mesh(core_radius=4e-6, outer_radius=24e-6, resolution=4)
    figure = mode_figure(space=space, field=space.points[:, 0], radius=4e-6, signed=True)
    field = figure.data[0]
    np.testing.assert_allclose(field.z[:, 0], -1)
    np.testing.assert_allclose(field.z[:, -1], 1)


def test_vertex_visibility() -> None:
    """Show vertices with the mesh by default, with independent overrides."""
    space = fiber_mesh(core_radius=4e-6, outer_radius=24e-6, resolution=4, order=2)
    field = space.points[:, 0]
    options = dict(space=space, field=field, radius=4e-6)
    assert len(mode_figure(**options).data) == 1
    markers = mode_figure(**options, show_edges=True).data[-1]
    expected = space.points[np.unique(space.cells[:, :3])] * 1e6
    np.testing.assert_allclose(np.column_stack((markers.x, markers.y)), expected)
    assert mode_figure(**options, show_edges=True, show_vertices=False).data[-1].mode == "lines"
    assert mesh_figure(space=space, show_edges=False, show_vertices=True).data[-1].mode == "markers"
    assert len(mesh_figure(space=space, show_edges=False).data) == 1


@pytest.mark.parametrize("order", [1, 2])
def test_triangular_grid(order):
    """Match plotted edge segments and the optional node layer to the mesh."""
    space = fiber_mesh(core_radius=4e-6, outer_radius=24e-6, resolution=4, order=order)
    figure = grid_figure(space=space)
    interior, boundary, nodes = figure.data
    points = space.points * 1e6
    np.testing.assert_array_equal(np.column_stack((nodes.x, nodes.y)), points)
    assert nodes.visible is False
    indices = {tuple(point): index for index, point in enumerate(points)}
    ring = space.cells[:, [0, 3, 1, 4, 2, 5]] if order == 2 else space.cells
    edges = np.stack((ring, np.roll(ring, -1, axis=1)), axis=-1).reshape(-1, 2)
    reference, counts = np.unique(np.sort(edges, axis=1), return_counts=True, axis=0)
    for trace, count in [(interior, 2), (boundary, 1)]:
        coordinates = np.column_stack((trace.x, trace.y)).reshape(-1, 3, 2)
        assert np.isnan(coordinates[:, 2]).all()
        actual = [[indices[tuple(point)] for point in pair] for pair in coordinates[:, :2]]
        np.testing.assert_array_equal(actual, reference[counts == count])


@pytest.mark.parametrize("order", [1, 2])
def test_tetrahedral_grid(order):
    """Check that the cut reveals original faces and keeps quadratic edge nodes."""
    space = box_mesh(size=(2e-6, 2e-6, 4e-6), shape=(3, 3, 5), order=order)
    figure = grid_figure(space=space, horizontal=True)
    exterior, _, cut, edges = figure.data
    assert exterior.visible and not cut.visible
    assert len(exterior.i) == len(space.boundary_facets) * order**2
    assert figure.layout.scene.xaxis.title.text == "z (µm)"
    points = space.points[:, [2, 0, 1]] * 1e6
    identifiers = {tuple(point): index for index, point in enumerate(points)}
    nodes = np.array([identifiers[tuple(point)] for point in np.column_stack((cut.x, cut.y, cut.z))])
    assert len(np.setdiff1d(nodes, space.boundary_facets)) > 0
    segments = np.column_stack((edges.x, edges.y, edges.z)).reshape(-1, 3, 3)
    lengths = np.linalg.norm(segments[:, 0] - segments[:, 1], axis=1)
    assert lengths.max() <= np.sqrt(3) / order + 1e-12
    assert all(any(set(face) <= set(cell) for cell in space.cells) for face in nodes[np.column_stack((cut.i, cut.j, cut.k))])
