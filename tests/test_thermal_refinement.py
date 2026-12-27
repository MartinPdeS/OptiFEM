import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.thermal_refinement import refine_thermal, thermal_indicators


@pytest.mark.parametrize("d", [2, 3])
def test_interface(d):
    m = fem.rectangle_mesh(size=(1, 1), shape=(4, 4)) if d == 2 else fem.box_mesh(size=(1, 1, 1), shape=(5, 5, 5))
    x = m.points[:, 0]
    k = np.where(x[m.cells].mean(axis=1) < 0.5, 1.0, 2.0)
    t = np.minimum(x, 0.5) + 0.5 * np.maximum(x - 0.5, 0)
    step = refine_thermal(mesh=m, temperature=t, conductivity=k)
    assert step.space is m and not step.budget_limited
    scores = thermal_indicators(mesh=m, temperature=x, conductivity=k)
    assert scores.sum() == pytest.approx(0.5 * np.sqrt(d - 1) / 4)
    assert np.all(np.any(x[m.cells[scores > 0]] == 0.5, axis=1))
    out = refine_thermal(mesh=m, temperature=x, conductivity=k, fraction=1)
    assert out.indicators[out.marked].sum() == pytest.approx(scores.sum())
    assert len(out.space.cells) > len(m.cells)
    np.testing.assert_allclose(np.bincount(out.space.parent_cells, weights=out.space.measures), m.measures)
    limited = refine_thermal(mesh=m, temperature=x, conductivity=k, fraction=1, max_cells=len(out.space.cells) - 1)
    assert limited.budget_limited and len(m.cells) < len(limited.space.cells) < len(out.space.cells)


def test_source_and_limits():
    m = fem.rectangle_mesh(size=(1, 1), shape=(2, 2))
    t = np.zeros(len(m.points))
    step = refine_thermal(mesh=m, temperature=t, source=2, max_cells=len(m.cells) + 1)
    assert step.space is m and step.budget_limited
    np.testing.assert_allclose(step.indicators, 2 * m.measures)
    for kw in (dict(source=np.inf), dict(conductivity=0), dict(fraction=False), dict(max_cells=1), dict(source=[1, 2])):
        with pytest.raises(ValueError):
            refine_thermal(mesh=m, temperature=t, **kw)
    with pytest.raises(ValueError):
        thermal_indicators(mesh=m, temperature=t * 1j)


@pytest.mark.parametrize("dim", [2, 3])
def test_exact_budget_planner(dim):
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(4, 3)) if dim == 2 else fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    rng = np.random.default_rng(42)
    for it in range(3):
        order = rng.permutation(len(mesh.cells)).astype(np.int32)[:60]
        children = [mesh] + [mesh.refine(marked=order[:i]) for i in range(1, len(order) + 1)]
        counts = [len(child.cells) for child in children]
        nodes = [len(child.points) for child in children]
        for cap in range(nodes[0], nodes[-1] + 1):
            assert mesh._space.refinement_prefix(order, counts[-1], cap) == np.searchsorted(nodes, cap, side="right") - 1
        assert np.all(np.diff(counts) >= 0)
        for limit in range(counts[0], counts[-1] + 1):
            assert mesh._space.refinement_prefix(order, limit) == np.searchsorted(counts, limit, side="right") - 1
        mesh = mesh.refine(marked=order[: len(order) // 3])
    with pytest.raises(ValueError):
        mesh._space.refinement_prefix(np.array([-1], dtype=np.int32), len(mesh.cells))
