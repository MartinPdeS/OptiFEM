"""Conservation and source symmetry checks for a cooled winding."""

import numpy as np
import pytest

from OptiFEM import rectangle_mesh
from OptiFEM.machine import winding_response


def test_winding():
    space = rectangle_mesh(size=(0.01, 0.02), shape=(5, 6))
    inputs = dict(space=space, permeability=4e-7 * np.pi, conductivity=5e7, thermal=1, length=0.03)
    base = winding_response(**inputs, current_density=1e7, copper_slope=0)
    assert base["watts"] == pytest.approx(0.01 * 0.02 * 0.03 * 1e14 / 5e7)
    support = dict(cells=np.ones(len(space.cells), bool), young=1e11, poisson=0.3, density=7800, expansion=1e-5)
    reverse = winding_response(**inputs, current_density=-2e7, copper_slope=0, support=support)
    np.testing.assert_allclose(reverse["flux"], -2 * base["flux"])
    np.testing.assert_allclose(reverse["force"], 4 * base["force"])
    np.testing.assert_allclose(reverse["rise"], 4 * base["rise"])
    assert reverse["travel"] > 0 and reverse["stress"].max() > 0
    assert np.all(reverse["frequencies"] > 0)
    hot = winding_response(**inputs, current_density=1e7, copper_slope=0.0039)
    assert hot["watts"] > base["watts"] and hot["change"] < 1e-8
    cold = winding_response(**inputs, current_density=0, copper_slope=0.0039)
    assert cold["watts"] == cold["rise"].max() == 0
    with pytest.raises(ValueError, match="feedback"):
        winding_response(**inputs, current_density=1e8, copper_slope=0.0039)
