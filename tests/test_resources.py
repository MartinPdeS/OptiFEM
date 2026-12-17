"""Scattering preflight and resource limits for Studio."""

from unittest.mock import patch
import pytest
from OptiFEM._resources import ScatteringBudget
from OptiFEM.builder import calculate


@pytest.fixture
def sphere():
    """Return a free-space sphere in a 1.2 µm cubic domain."""
    return dict(format=3, physics="scattering", grid=[6] * 3, size=[1.2] * 3, wavelength=1, bg=dict(n=1, loss=0), items=[dict(kind="sphere", op="layer", center=[0] * 3, size=[0.4] * 3, mat=dict(n=1.2, loss=0.01))])


def test_dynamic_budget(sphere):
    """Pass the legacy cell limit and reject the same solve with less available memory."""
    sphere["grid"] = [15] * 3
    with patch("OptiFEM._resources.available_memory", return_value=(8192, False)):
        result = calculate(project=sphere, solve=False)
    assert result["quality"]["total"] > 54000
    stats = result["resources"]
    assert stats["method"] == "GMRES" and stats["unknowns"] > 54000
    assert stats["warning"] is None
    with patch("OptiFEM._resources.available_memory", return_value=(2048, False)):
        preview = calculate(project=sphere, solve=False)
        assert "RAM estimate" in preview["resources"]["warning"]
        with pytest.raises(ValueError, match="RAM estimate"):
            calculate(project=sphere, solve=True)
        allowed = calculate(project={**sphere, "ramPercent": 80}, solve=False)
        assert allowed["resources"]["warning"] is None
        assert allowed["meshId"] == result["meshId"]


@pytest.mark.parametrize("order", [1, 2])
def test_exact_numbering(sphere, order):
    """Check that preflight includes fitted boundaries, PML and local enrichment."""
    pytest.importorskip("scipy")
    sphere.update(order=order, grid=[4] * 3, linearSolver="iterative")
    with patch("OptiFEM._resources.available_memory", return_value=(8192, False)):
        preview = calculate(project=sphere, solve=False)
        data = calculate(project=sphere, solve=True)
    assert preview["resources"]["unknowns"] == dict(data["metrics"])["Free unknowns"]
    assert data["resources"]["elapsedSeconds"] > 0
    assert data["resources"]["seconds"] > 0


def test_preflight_guards(sphere):
    """Ensure budget checks precede native refinement and the sparse solve."""
    with patch("OptiFEM._resources.available_memory", return_value=(4096, False)):
        with pytest.raises(ValueError, match="Mesh preview needs"):
            calculate(project={**sphere, "grid": [100000] * 3}, solve=False)
        with pytest.raises(ValueError, match="Estimated solve"):
            calculate(project={**sphere, "maxMinutes": 0.001}, solve=True)
        for settings in (dict(ramPercent=81), dict(ramPercent=0), dict(maxMinutes=-1)):
            with pytest.raises(ValueError):
                calculate(project={**sphere, **settings}, solve=False)


def test_solver_costs():
    """Check nonlinear direct fill, enrichment overhead and the memory override."""
    budget = ScatteringBudget(available=4096, limit=1638, minutes=0, order=1, fallback=False)
    auto = budget.estimate(cells=40000, unknowns=45000, solver="auto")
    direct = budget.estimate(cells=40000, unknowns=45000, solver="direct")
    assert auto["peakMiB"] < direct["peakMiB"]
    assert not auto["warning"] and "GMRES" in direct["warning"]
    enriched = ScatteringBudget(available=4096, limit=1638, minutes=0, order=2, fallback=False)
    assert enriched.estimate(cells=40000, unknowns=45000, solver="auto")["peakMiB"] > auto["peakMiB"]
