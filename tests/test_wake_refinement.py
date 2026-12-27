"""Regression against the independent incompressible periodic-array comparison."""

import pytest
from OptiFEM.wake import cylinder_wake


def test_cylinder_drag_refinement():
    """Refine the Re 100 lattice relative to the OpenFOAM screening run.

    The reference is the mean over convective times 19.2–32 from
    MartinPdeS/OptiFEM-Benchmarks actions run 51938402240. It is an
    independent discretization with different startup and closure.
    """
    reference = 1.585385925058548
    differences = []
    for diameter in (10, 12, 16, 20):
        result = cylinder_wake(reynolds=100, diameter=diameter, speed=1)
        differences.append(abs(result["drag"] / reference - 1))
        assert len(result["frames"]) == len(result["times"]) == 32
    assert differences == sorted(differences, reverse=True)
    assert differences[-1] < 0.08
    with pytest.raises(ValueError):
        cylinder_wake(reynolds=100, diameter=20.0, speed=1)
