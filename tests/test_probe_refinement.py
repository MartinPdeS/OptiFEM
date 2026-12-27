"""Probe clipping, conformity, ancestry and failure paths."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.probe_refinement import refine_probe
from OptiFEM.mesh_checks import validate_mesh


@pytest.mark.parametrize("scale", [1e-9, 1, 1e3])
@pytest.mark.parametrize("dim", [2, 3])
def test_probe(scale, dim):
    m = fem.rectangle_mesh(size=(scale, scale), shape=(3, 3)) if dim == 2 else fem.box_mesh(size=(scale,) * 3, shape=(4,) * 3)
    a = np.array([0, 0.12, 0.19])[:dim] * scale
    b = np.array([1, 0.74, 0.86])[:dim] * scale
    opts = dict(mesh=m, region="background", max_chord=scale / 8)
    fit = refine_probe(start=a, end=b, **opts)
    reverse = refine_probe(start=b, end=a, **opts)
    assert fit.status == reverse.status == "satisfied"
    assert fit.maxima[0] > scale / 8 >= fit.maxima[-1]
    np.testing.assert_array_equal(fit.space.cells, reverse.space.cells)
    validate_mesh(points=fit.space.points, cells=fit.space.cells, require_positive=True, intersections=False, expected_measure=scale**dim)
    np.testing.assert_allclose(np.bincount(fit.parent_cells, weights=fit.space.measures), m.measures, rtol=1e-12, atol=0)


def test_diagonal_and_limits():
    m = fem.rectangle_mesh(size=(1, 1), shape=(1, 1))
    opts = dict(mesh=m, start=(0, 0), end=(1, 1), region="background", max_chord=0.25)
    fit = refine_probe(**opts)
    assert fit.status == "satisfied"
    assert fit.maxima[0] == pytest.approx(np.sqrt(2))
    assert fit.maxima[-1] == pytest.approx(np.sqrt(2) / 8)
    for limits in (dict(max_nodes=4), dict(max_cells=3)):
        result = refine_probe(**opts, **limits)
        assert result.status == "budget_reached" and result.space is m
    assert refine_probe(**opts, max_passes=1).status == "pass_limit"
    for bad in (dict(start=(-1, -1)), dict(end=(0, 0)), dict(max_chord=np.nan), dict(region="missing"), dict(max_nodes=3), dict(max_passes=True)):
        with pytest.raises(ValueError):
            refine_probe(**(opts | bad))


def test_selected_material():
    model = fem.Sample(size=(1, 1, 1))
    model.add_layer(name="skin", thickness=0.25)
    m = model.mesh(resolution=0.25)
    opts = dict(mesh=m, region="skin", max_chord=0.07)
    fit = refine_probe(start=(0.43, 0.31, 0), end=(0.43, 0.31, 1), **opts)
    assert fit.status == "satisfied"
    np.testing.assert_array_equal(fit.space.cell_labels, m.cell_labels[fit.parent_cells])
    with pytest.raises(ValueError, match="intersection"):
        refine_probe(start=(0.4, 0.4, 0.5), end=(0.6, 0.6, 0.5), **opts)
