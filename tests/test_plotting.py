"""Numerical checks for optional interactive views."""

import numpy as np
import pytest
from OptiFEM import box_mesh, fiber_mesh

pytest.importorskip("plotly")
from OptiFEM.plotting import mesh_figure, mode_figure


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
