"""Check free vibration after release and response symmetry."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.impact import impact_response


def test_impact_energy():
    mesh = fem.box_mesh(size=(0.01, 0.002, 0.002), shape=(4, 2, 2))
    solid = fem.ElasticSolid(space=mesh, young=1e9, poisson=0.3, clamp="x_min")
    load = np.zeros_like(mesh.points)
    load[mesh.points[:, 0] == mesh.points[:, 0].max(), 2] = 0.1
    args = dict(solid=solid, density=1000, duration=2e-5, pulse=5e-6)
    forward, energy = impact_response(**args, forces=load, steps=40)
    assert energy[10] > 0
    np.testing.assert_allclose(energy[10:], energy[10], rtol=1e-10)
    np.testing.assert_allclose(forward[:, mesh.points[:, 0] == mesh.points[:, 0].min()], 0)
    reverse, _ = impact_response(**args, forces=-load, steps=40)
    np.testing.assert_allclose(forward, -reverse)
    with pytest.raises(ValueError, match="four"):
        impact_response(**args, forces=load, steps=10)
