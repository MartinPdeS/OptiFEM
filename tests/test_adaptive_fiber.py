"""Guided-mode identification, convergence and honest stopping states."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, j1, jn_zeros, k0, k1

from OptiFEM import adaptive_fiber


def solve(**options):
    settings = dict(core_radius=4.1e-6, outer_radius=32.8e-6, aperture=0.14, cladding=1.444023621703261, wavelength=1.55e-6, max_deviation=1e-9, atol=2e-6, max_iterations=3)
    return adaptive_fiber.solve_lp01_adaptive(**(settings | options))


@pytest.mark.parametrize("wavelength", [1.31e-6, 1.55e-6, 1.65e-6])
def test_reference_and_overlap(wavelength):
    """Use SciPy Bessel functions independently of engine quadrature."""
    v = 2 * np.pi * 4.1e-6 * 0.14 / wavelength

    def characteristic(u):
        w = np.sqrt(v**2 - u**2)
        return u * j1(u) / j0(u) - w * k1(w) / k0(w)

    root = brentq(characteristic, 0, min(v, jn_zeros(0, 1)[0]) - 1e-10)
    expected = np.hypot(1.444023621703261, 0.14 * np.sqrt(1 - (root / v) ** 2))
    result = solve(wavelength=wavelength)
    assert result.converged
    assert abs(result.reference_index - expected) < 1e-12
    assert [s.resolution for s in result.history] == [3, 6, 12]
    assert [s.consecutive_passes for s in result.history] == [0, 1, 2]
    assert result.history[0].index_change is None
    assert all(s.overlap > 0.999 and s.guided and max(s.core_error_bound, s.outer_error_bound) <= 1e-9 for s in result.history)
    assert abs(result.history[-1].effective_index - expected) < 1e-8
    assert result.field @ (result.fit.space.mass() @ result.field) == pytest.approx(1.0)
    assert result.field[0] > 0


def test_reordered_modes(monkeypatch):
    solve_modes = adaptive_fiber.solve_modes

    def reverse(**kwargs):
        indices, fields = solve_modes(**kwargs)
        return indices[::-1], -fields[:, ::-1]

    monkeypatch.setattr(adaptive_fiber, "solve_modes", reverse)
    result = solve(consecutive=1, atol=0, rtol=1e-6)
    assert result.converged and len(result.history) == 2
    assert result.history[-1].reference_error < 2e-7
    assert result.field[0] > 0


def test_finite_extent_blocks_false_convergence():
    result = solve(outer_radius=9e-6)
    assert result.status == "target_not_reached"
    assert result.history[-1].index_change < 1e-7
    assert result.history[-1].reference_error > 5e-5
    assert result.history[-1].consecutive_passes == 0


def test_stops():
    result = solve(max_cells=407)
    assert result.status == "budget_reached" and result.fit is None and not result.history
    result = solve(max_cells=500)
    assert result.status == "budget_reached" and len(result.history) == 1
    assert len(result.fit.space.cells) == 408 and result.field is not None
    assert solve(max_iterations=2).status == "target_not_reached"
    assert solve(max_deviation=1e-22).status == "mesh_failed"
    result = solve(outer_radius=5e-6, minimum_overlap=0.999)
    assert result.status == "mode_unresolved"
    assert len(result.history) == 1 and result.history[0].overlap < 0.999


def test_solver_failure(monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("factorization failed")

    monkeypatch.setattr(adaptive_fiber, "solve_modes", fail)
    result = solve()
    assert result.status == "solver_failed" and "factorization" in result.message
    assert result.fit is None and result.field is None


@pytest.mark.parametrize("invalid", [dict(wavelength=1e-9), dict(cladding=0), dict(consecutive=0), dict(max_iterations=True), dict(max_cells=-1), dict(minimum_overlap=np.nan), dict(atol=-1), dict(atol=0, rtol=0), dict(atol=1e-18)])
def test_invalid(invalid):
    with pytest.raises(ValueError):
        solve(**invalid)
