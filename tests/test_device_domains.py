"""Verification with independent balances, closed forms and symmetry."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.energy_devices import charge_electrode, induction_rotor, radiating_panel, thermoelectric_leg, porous_flow
from OptiFEM.field_devices import space_charge, sloshing_mode, nozzle_flow, phased_pressure
from OptiFEM.structural_response import plastic_loading, fatigue_life, shear_fracture


def test_charging():
    mesh = fem.rectangle_mesh(size=(1e-4, 5e-5), shape=(12, 7))
    args = dict(mesh=mesh, diffusivity=1e-10, current=20, exchange=10, capacity=2e4, initial=0.2, duration=500, steps=32, resistivity=0.1, cooling=10, ambient=298)
    state = charge_electrode(**args)
    assert state["mean"][-1] == pytest.approx(0.2 + 20 * 500 / (96485.33212 * 2e4 * 1e-4))
    assert state["temperature"][-1] > 298
    assert state["balance"] < 1e-11
    with pytest.raises(ValueError, match="filling"):
        charge_electrode(**dict(args, duration=10000))


def test_slip():
    mesh = fem.rectangle_mesh(size=(0.01, 0.01), shape=(20, 20))
    xy = mesh.points[mesh.cells].mean(axis=1) - mesh.points.mean(axis=0)
    args = dict(mesh=mesh, conductivity=np.where(np.linalg.norm(xy, axis=1) < 0.003, 3e7, 0), frequency=50, field=0.2, length=0.015)
    zero = induction_rotor(**args, rpm=3000)
    assert zero["torque"] == zero["watts"] == 0
    a = induction_rotor(**args, rpm=2400)
    b = induction_rotor(**args, rpm=3600)
    assert a["torque"] > 0 > b["torque"]
    assert a["torque"] == pytest.approx(-b["torque"], rel=1e-5)
    assert a["watts"] == pytest.approx(0.015 * mesh.measures @ a["loss"])
    assert a["watts"] == pytest.approx(2 * np.pi * 10 * a["torque"], rel=0.01)


def test_panel_and_leg():
    mesh = fem.rectangle_mesh(size=(0.002, 0.001), shape=(8, 5))
    T, q, error = radiating_panel(mesh=mesh, conductivity=15, thickness=0.0001, emissivity=0.85, absorbed=400, surroundings=210)
    np.testing.assert_allclose(T, (210**4 + 400 / (0.85 * 5.670374419e-8)) ** 0.25)
    assert error < 1e-10
    T, q, cold, voltage = thermoelectric_leg(mesh=mesh, conductivity=1e5, thermal=1.5, current=1e6, seebeck=0.0002, hot=300, load=5000)
    assert cold == pytest.approx((1.5 * 300 / 0.002 + 5000 + 1e12 * 0.002 / 2e5) / (1.5 / 0.002 + 200))
    assert voltage == pytest.approx(0.02 + 0.0002 * (300 - cold))


def test_filter():
    mesh = fem.rectangle_mesh(size=(0.01, 0.002), shape=(10, 5))
    p, v, inlet, outlet = porous_flow(mesh=mesh, permeability=1e-12, viscosity=0.001, drop=1000)
    np.testing.assert_allclose(v[:, 0], 1e-4)
    assert inlet == pytest.approx(0.002 * 1e-4)
    assert outlet == pytest.approx(inlet)


def test_electrostatic_equilibria():
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(32, 8))
    neutral = space_charge(mesh=mesh, density=1e17, thermal_voltage=2)
    np.testing.assert_allclose(neutral["charge"], 0)
    doping = np.where(mesh.points[:, 0] < mesh.points[:, 0].mean(), -1e21, 1e21)
    state = space_charge(mesh=mesh, density=1e16, thermal_voltage=0.026, doping=doping)
    assert np.ptp(state["potential"]) == pytest.approx(2 * 0.026 * np.arcsinh(5e4), rel=1e-5)
    np.testing.assert_allclose(state["electrons"] * state["positive"], 1e32)


def test_wave_and_shock():
    mesh = fem.rectangle_mesh(size=(0.02, 0.01), shape=(20, 20))
    pressure, f = sloshing_mode(points=mesh.points, mode=1, amplitude=0.0001, density=1000, phases=16)
    np.testing.assert_allclose(pressure[0], -pressure[8])
    assert f == pytest.approx(np.sqrt(9.80665 * np.pi / 0.02 * np.tanh(np.pi / 2)) / (2 * np.pi))
    p = phased_pressure(mesh=mesh, speed=1500, frequency=2e5, pressure=1, loss=0.05, focus=0.012, steering=0, elements=4)
    np.testing.assert_allclose(abs(p[mesh.points[:, 0] == mesh.points[:, 0].min()]), 1)
    state = nozzle_flow(position=np.linspace(0, 1, 101), ratio=3, shock=0.8, temperature=300, pressure=1e5)
    assert state["mach"][50] == pytest.approx(1)
    assert state["mach"][79] > 1 > state["mach"][80]
    assert state["imbalance"] < 1e-10
    assert 0 < state["recovery"] < 1


def test_yield_and_life():
    from OptiFEM.device_physics import plane_load

    space = fem.box_mesh(size=(0.01, 0.002, 0.002), shape=(4, 2, 2))
    beam = fem.ElasticSolid(space=space, young=70e9, poisson=0.3, clamp="x_min")
    normal, area = plane_load(space, "x_max")
    state, plastic = plastic_loading(solid=beam, forces=normal * area[:, None] * 130e6, yield_stress=120e6, hardening=30e9, steps=4)
    assert plastic.max() > 0
    assert np.max(state.von_mises - 120e6 - 30e9 * plastic) < 100
    damage, life = fatigue_life(stress=np.array([5e7, 1e8]), strength=1e9, exponent=-0.1, cycles=5e9)
    assert life == pytest.approx(5e9)
    assert damage.max() == pytest.approx(1)


def test_notch():
    mesh = fem.rectangle_mesh(size=(0.002, 0.001), shape=(24, 12))
    history, _, _ = shear_fracture(mesh=mesh, modulus=1e9, toughness=100, scale=0.00015, opening=1e-5, notch=0.25, steps=4)
    assert history.max() == 1
    assert np.all(np.diff(history, axis=0) >= 0)
    assert history[-1].sum() > history[0].sum()
