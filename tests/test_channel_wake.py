"""Planar wake convergence and boundary conditions."""

import numpy as np
import pytest
import OptiFEM as fem


def test_open_channel_wake():
    """Recover the analytical downstream parabolic shape as the grid tightens."""
    x, y = np.meshgrid(np.linspace(0, 0.02, 33), np.linspace(0, 0.01, 17))
    index = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()[:, None]
    cells = np.vstack((index + [0, 1, 34], index + [0, 34, 33]))
    mesh = fem.FunctionSpace(points=np.column_stack((x.ravel(), y.ravel())), cells=cells)
    errors = []
    for resolution in (32, 64):
        result = fem.channel_wake(mesh=mesh, speed=0.01, viscosity=0.001, density=1000, duration=0.5, resolution=resolution, intervals=4)
        velocity = result["velocity"][-1].reshape(*x.shape, 2)
        profile = 0.04 * (y[:, 0] / 0.01) * (1 - y[:, 0] / 0.01)
        errors.append(np.max(np.abs(velocity[:, 24, 0] - profile)) / 0.01)
        np.testing.assert_allclose(velocity[[0, -1]], 0)
        np.testing.assert_allclose(result["times"], np.linspace(0, 0.5, 5))
    assert errors[1] < errors[0] < 0.15
    assert errors[1] < 0.06
    assert result["imbalance"] < 0.03
    np.testing.assert_allclose(result["drop"], 8 * 0.001 * 0.01 * 0.02 / 0.01**2, rtol=0.15)


@pytest.mark.parametrize("duration, viscosity, parameter, evidence", [(1e-6, 0.001, "duration", "cells per step"), (0.5, 0.025, "resolution", "relaxation time"), (0.5, 1.0, "model", "viscosity")])
def test_wake_limits(duration, viscosity, parameter, evidence):
    """Distinguish a short recording from grid and fluid incompatibilities."""
    mesh = fem.FunctionSpace(points=np.array([[0, 0], [0.02, 0], [0, 0.01], [0.02, 0.01]]), cells=np.array([[0, 1, 3], [0, 3, 2]]))
    with pytest.raises(ValueError, match=evidence) as caught:
        fem.channel_wake(mesh=mesh, speed=0.01, viscosity=viscosity, density=1000, duration=duration, resolution=64, intervals=4)
    assert caught.value.diagnostic["parameter"] == parameter
