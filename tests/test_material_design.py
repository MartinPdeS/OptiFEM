"""Directional and exact scaling checks for fixed-load material derivatives."""

import numpy as np
import OptiFEM as fem
import pytest


@pytest.mark.parametrize("mechanical", [True, False])
@pytest.mark.parametrize("compliance", [True, False])
def test_material_response(mechanical, compliance):
    space = fem.box_mesh(size=[2, 1, 1], shape=[5, 4, 3])
    x, y, z = space.points.T
    force = (x == 2).astype(float)
    obs = ((x > 1) & (y < 0.5)).astype(float)
    if mechanical:
        force = force[:, None] * [1, 0.2, -0.4]
        obs = obs[:, None] * [0.2, 0.1, -0.5]
    options = dict(space=space, load=force, observation=None if compliance else obs, poisson=0.26 if mechanical else None)
    rng = np.random.default_rng(42)
    values = 2 + rng.random(len(space.cells))
    response = fem.material_response(coefficient=values, **options)
    assert response.gradient @ values == pytest.approx(-response.value, rel=1e-10)
    assert np.all(response.state[x == 0] == 0)
    for step in (1e-4, 1e-5):
        d = rng.normal(size=len(values))
        plus, minus = (fem.material_response(coefficient=values + sign * step * d, **options).value for sign in [1, -1])
        np.testing.assert_allclose(response.gradient @ d, (plus - minus) / (2 * step), rtol=1e-6, atol=1e-8)


def test_plate():
    space = fem.rectangle_mesh(size=(1, 1), shape=(12, 6))
    x = space.points[:, 0]
    rhs = space.integral_weights(coefficient=2)
    result = fem.material_response(space=space, coefficient=1, load=rhs, fixed=["x_min", "x_max"])
    np.testing.assert_allclose(result.state, x * (1 - x), atol=1e-12)
    with pytest.raises(ValueError):
        fem.material_response(space=space, coefficient=0, load=rhs)
