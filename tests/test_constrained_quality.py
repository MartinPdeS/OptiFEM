import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.constrained_quality import optimize_constrained, _constraints


def test_smooth_interior():
    m = fem.rectangle_mesh(size=(1, 1), shape=(2, 2))
    p = m.points.copy()
    p[(p == 0.5).all(axis=1), 0] = 0.05
    m = fem.FunctionSpace(points=p, cells=m.cells)
    out = optimize_constrained(mesh=m, max_cells=8, intersections=True)
    assert out.quality_report()["minimum"] > m.quality_report()["minimum"]
    np.testing.assert_array_equal(out.points[m.boundary_facets], m.points[m.boundary_facets])
    with pytest.raises(ValueError):
        optimize_constrained(mesh=m, max_cells=7)


def test_tetra_constraints():
    model = fem.Sample(size=(1, 1, 1))
    model.add_layer(name="cap", thickness=0.25)
    m = model.mesh(resolution=0.3)
    m = m.refine(marked=np.arange(0, len(m.cells), 5))
    out = optimize_constrained(mesh=m, max_cells=len(m.cells) + 100, passes=2)
    for a, b in zip(_constraints(m), _constraints(out), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.bincount(m.cell_labels, weights=m.measures), np.bincount(out.cell_labels, weights=out.measures))
    assert out.quality_report()["minimum"] >= m.quality_report()["minimum"]
