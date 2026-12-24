"""Test goal-driven bisection against an independent enriched primal solve."""

import numpy as np
import pytest
import OptiFEM as fem


def test_goal_balance():
    """Summed local residuals recover the exact discrete observable change."""
    mesh = fem.box_mesh(size=(1, 1.3, 1), shape=(5, 4, 4))
    x, y, z = mesh.points[mesh.cells].mean(1).T
    source = (x < 0.45).astype(float)
    detector = np.exp(-15 * ((y - 0.7) ** 2 + (x - 0.9) ** 2))
    refined, value, indicators = fem.goal_refine(mesh=mesh, source=source, detector=detector, diffusion=1 + z, reaction=2)
    fine = mesh.refine(marked=np.arange(len(x)))
    parents = fine.parent_cells
    solution = (fine.stiffness(coefficient=1 + z[parents]) + fine.mass(coefficient=2)).solve(rhs=fine.integral_weights(coefficient=source[parents]))
    change = fine.integral_weights(coefficient=detector[parents]) @ solution - value
    assert abs(change) > 1e-8
    assert indicators.sum() == pytest.approx(change, rel=1e-6, abs=1e-13)
    assert len(mesh.cells) < len(refined.cells) < len(fine.cells)
    assert refined.measures.sum() == pytest.approx(1.3)
