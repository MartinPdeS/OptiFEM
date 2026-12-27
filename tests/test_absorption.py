"""Conservation and positivity between unrelated simplex grids."""

import numpy as np
import pytest
from OptiFEM.absorption import absorption_load
from OptiFEM.meshes import box_mesh, rectangle_mesh
from OptiFEM.mixed import ConstrainedSystem
from OptiFEM.space import FunctionSpace


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("scale", [1.0, 1e-6])
def test_power_and_moments(dimension, scale):
    def grid(n):
        if dimension == 2:
            return rectangle_mesh(size=[scale] * 2, shape=(n, n + 1))
        return box_mesh(size=[scale] * 3, shape=(n, n + 1, n), grading=[1, 1.5, 1])

    optical, thermal = grid(5), grid(4)
    x = optical.points[:, 0] / scale
    field = np.column_stack([x + 1j, 1j * x])
    # |E|² = 1+2x². Normalize the physical units to 10 W or 10 W/m.
    rhs = absorption_load(optical=optical, thermal=thermal, field=field, loss=6 / scale**dimension, batch_cells=17)
    assert rhs.min() >= 0
    assert rhs.sum() == pytest.approx(10, abs=1e-11)
    np.testing.assert_allclose(rhs @ thermal.points / scale, [6] + [5] * (dimension - 1), rtol=1e-12)
    fixed = np.flatnonzero(thermal.points[:, 0] == 0)
    state = ConstrainedSystem(matrix=thermal.stiffness(coefficient=1), dofs=fixed, values=np.zeros(len(fixed))).solve(rhs=rhs)
    assert -state.residual[fixed].sum() == pytest.approx(10, abs=1e-10)


def test_cell_loss():
    mesh = rectangle_mesh(size=(1, 1), shape=(1, 1))
    rhs = absorption_load(optical=mesh, thermal=mesh, field=np.ones(4), loss=[0, 2])
    expected = np.zeros(4)
    expected[mesh.cells[1]] = 1 / 3
    np.testing.assert_allclose(rhs, expected, atol=1e-14)


def test_domain():
    mesh = rectangle_mesh(size=(1, 1), shape=(1, 1))
    for other in (rectangle_mesh(size=(2, 1), shape=(1, 1)), FunctionSpace(points=mesh.points + 1, cells=mesh.cells)):
        with pytest.raises(ValueError, match="match|outside"):
            absorption_load(optical=mesh, thermal=other, field=np.ones(4), loss=1)


@pytest.mark.parametrize("params", [dict(loss=-1), dict(loss=[0]), dict(field=[1] * 3), dict(batch_cells=0), dict(field=[np.inf] * 4)])
def test_bad_input(params):
    mesh = rectangle_mesh(size=(1, 1), shape=(1, 1))
    with pytest.raises(ValueError):
        absorption_load(optical=mesh, thermal=mesh, **{"field": np.ones(4), "loss": 1, **params})
