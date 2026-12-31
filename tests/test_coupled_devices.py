"""Conservation across energy, mechanical and acoustic interfaces."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.coupled_devices import parallel_cells, acoustic_heating, cooled_drive


def test_parallel_cells():
    mesh = fem.rectangle_mesh(size=(0.04, 0.02), shape=(12, 8))
    x = mesh.points[mesh.cells, 0].mean(axis=1) - mesh.points[:, 0].mean()
    labels = np.where(x < -0.002, 1, np.where(x > 0.002, 2, 0))
    state = parallel_cells(mesh=mesh, labels=labels, depth=0.05, capacity=10800, current=8, resistance=0.025, initial=0.2, ambient=298, cooling=100, duration=500, steps=20, fade=0.0001)
    assert state["amps"].sum() == pytest.approx(8)
    assert state["soc"][-1].mean() == pytest.approx(0.2 + 4 * 500 / 10800)
    assert state["temperature"][-1].max() > 298
    assert state["generated"] == pytest.approx(state["stored"] + state["removed"], rel=1e-10)
    assert min(state["ageing"]) > 0


def test_ultrasound_power():
    mesh = fem.rectangle_mesh(size=(0.02, 0.01), shape=(22, 20))
    args = dict(mesh=mesh, frequency=2e5, speed=1480, density=1000, loss=0.05, elements=4, focus=0.012, steering=0, d33=300e-12, resonance=2.3e5, quality=10, impedance=2e6, thermal=0.6, ambient=298)
    low = acoustic_heating(**args, voltage=4)
    high = acoustic_heating(**args, voltage=8)
    assert low["absorbed"] > 0
    assert low["absorbed"] == pytest.approx(low["input_power"], rel=1e-9)
    assert high["absorbed"] == pytest.approx(4 * low["absorbed"])
    np.testing.assert_allclose(high["temperature"] - 298, 4 * (low["temperature"] - 298), atol=1e-11)


def test_cooled_motor():
    mesh = fem.rectangle_mesh(size=(0.03, 0.03), shape=(10, 10))
    r = mesh.points[mesh.cells].mean(axis=1) - mesh.points.mean(axis=0)
    state = cooled_drive(mesh=mesh, rotor=np.linalg.norm(r, axis=1) < 0.01, conductivity=3e7, frequency=50, rpm=1800, field=0.18, length=0.01, cooling=100, ambient=298)
    assert state["watts"] == pytest.approx(state["removed"], rel=1e-8)
    assert state["torque"] > 0 and state["stress"].max() > 0
    assert state["temperature"].max() > 298 and min(state["frequencies"]) > 0
