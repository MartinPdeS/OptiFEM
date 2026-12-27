"""Steady conduction targets, material transfer and stop conditions."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import adaptive_thermal as thermal


@pytest.mark.parametrize("dimension", [2, 3])
def test_manufactured_solution(dimension):
    # T = 300 + sum x_i(1-x_i) on the unit square or cube.
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(3, 3)) if dimension == 2 else fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))

    def exact(x):
        return 300 + (x * (1 - x)).sum(axis=1)

    result = thermal.solve_thermal_adaptive(mesh=mesh, conductivity=1, source=2 * dimension, wall_temperature=exact, atol=0.01, reference=300 + dimension / 6, max_iterations=13, max_cells=15000, intersections=True)
    assert result.converged
    history = result.history
    assert history[0].change is None
    assert history[-1].consecutive_passes == 2
    assert history[-1].reference_error <= 0.01 < history[0].reference_error
    assert history[-1].indicator <= 0.5 * history[0].indicator
    assert history[-1].marked == 0
    for step in history:
        assert step.heat_input == pytest.approx(2 * dimension)
        assert step.heat_removed == pytest.approx(step.heat_input, abs=1e-8)
        assert step.free_residual < 1e-8
    field = result.field
    wall = np.unique(field.space.boundary_facets)
    np.testing.assert_allclose(field.values[wall], exact(field.space.points[wall]), rtol=0, atol=1e-11)
    assert len(field.space.cells) == history[-1].cells


def test_material_and_load_transfer():
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(4, 4))
    left = mesh.points[mesh.cells, 0].mean(axis=1) < 0.5
    result = thermal.solve_thermal_adaptive(mesh=mesh, conductivity=np.where(left, 1.0, 3.0), source=np.where(left, 100.0, 0.0), wall_temperature=300, atol=1e-10, quantity="peak", max_iterations=4)
    assert result.status == "target_not_reached"
    assert len(result.history) == 4
    field = result.field
    x = field.space.points[field.space.cells, 0].mean(axis=1)
    np.testing.assert_array_equal(field.coefficient, np.where(x < 0.5, 1.0, 3.0))
    np.testing.assert_array_equal(result.source, np.where(x < 0.5, 100.0, 0.0))
    for before, after in zip(result.history, result.history[1:]):
        assert after.change == pytest.approx(abs(after.peak - before.peak))
        assert after.heat_input == pytest.approx(50)
        assert after.cells > before.cells


def run(**options):
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(2, 2))
    settings = dict(mesh=mesh, conductivity=1, source=10, wall_temperature=0, atol=1)
    return thermal.solve_thermal_adaptive(**(settings | options))


def test_no_extra_work(monkeypatch):
    def unexpected(**kw):
        pytest.fail("No refinement should run on an exhausted budget.")

    monkeypatch.setattr(thermal, "_refine_scores", unexpected)
    initial = run(max_cells=7)
    assert initial.status == "budget_reached" and initial.field is None and not initial.history
    for limits in (dict(max_nodes=9), dict(max_cells=8)):
        result = run(**limits)
        assert result.status == "budget_reached" and len(result.history) == 1
        assert result.history[0].budget_limited
    assert run(max_iterations=1).status == "target_not_reached"


def test_refinement_failure_preserves_field(monkeypatch):
    def fail(**kw):
        raise RuntimeError("mesh generation failed")

    monkeypatch.setattr(thermal, "_refine_scores", fail)
    result = run()
    assert result.status == "refinement_failed"
    assert len(result.history) == 1 and len(result.field.values) == 9
    np.testing.assert_array_equal(result.source, np.full(8, 10.0))


def test_limits_and_stagnation():
    result = run(max_nodes=10, fraction=1)
    assert result.status == "budget_reached" and len(result.field.values) == 10
    assert result.history[0].budget_limited and result.history[0].marked > 0
    assert run(max_cells=9).status == "budget_reached"
    assert run(source=0).status == "stagnated"
    assert run(source=-100).status == "solver_failed"
    assert run(atol=0, rtol=0.5, reference=100, max_iterations=3).status == "target_not_reached"
    assert run(atol=0, rtol=0.5, indicator_ratio=0.9, consecutive=1).converged


@pytest.mark.parametrize("bad", [dict(max_nodes=0), dict(consecutive=False), dict(fraction=0), dict(indicator_ratio=1), dict(quantity="average"), dict(atol=-1), dict(wall_temperature=[0, 0]), dict(wall_temperature=-1), dict(reference=np.nan), dict(source=np.inf)])
def test_invalid(bad):
    with pytest.raises(ValueError):
        run(**bad)
