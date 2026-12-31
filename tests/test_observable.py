"""Sensitivities of analytical functions and assembled systems."""

import numpy as np
import pytest
import OptiFEM as fem


def test_stencils():
    result = fem.observable_sensitivity(evaluate=lambda x, y: dict(signal=x**3 + 1j * y**2, vector=np.array([x * y, x + y])), parameters={"x": 2.0, "y": 3.0}, steps={"x": 0.2, "y": 0.1}, bounds={"y": (0, 3)})
    assert result.evaluations == 8
    assert result.scheme == {"x": "centered", "y": "backward"}
    assert result.derivatives["x"]["signal"] == pytest.approx(12.01)
    assert result.change["x"]["signal"] == pytest.approx(0.03)
    assert result.derivatives["y"]["signal"] == pytest.approx(6j)
    np.testing.assert_allclose(result.derivatives["x"]["vector"], [3, 1])
    with pytest.raises(ValueError, match="bounds"):
        fem.observable_sensitivity(evaluate=lambda x: dict(v=x), parameters={"x": 0.0}, steps={"x": 1.0}, bounds={"x": (0, 1)})
    for callback in (lambda x: dict(y=[1] if x == 0 else [1, 2]), lambda x: dict(y=np.nan), lambda x: dict(y=0) if x == 0 else dict(z=0)):
        with pytest.raises(ValueError):
            fem.observable_sensitivity(evaluate=callback, parameters={"x": 0}, steps={"x": 0.1})


def test_joule_power():
    u = pytest.importorskip("pint").UnitRegistry()
    mesh = fem.box_mesh(size=[2, 1, 1] * u.cm, shape=(4, 2, 2))

    def solve(voltage, conductivity):
        current = fem.CurrentSolver(mesh=mesh, conductivity=conductivity)
        current.set_voltage(boundary="x_min", voltage=0)
        current.set_voltage(boundary="x_max", voltage=voltage)
        return {"power": current.solve().dissipated_power * u.W}

    result = fem.observable_sensitivity(evaluate=solve, parameters=dict(voltage=2 * u.V, conductivity=4 * u.S / u.m), steps=dict(voltage=10 * u.mV, conductivity=0.1 * u.S / u.m), bounds=dict(voltage=(2 * u.V, None)))
    assert result.scheme["voltage"] == "forward"
    assert result.derivatives["voltage"]["power"].to("A").magnitude == pytest.approx(0.08)
    assert result.derivatives["conductivity"]["power"].to("W*m/S").magnitude == pytest.approx(0.02)


def test_temperature_steps_and_reused_buffers():
    u = pytest.importorskip("pint").UnitRegistry()
    buffer = np.empty(2)

    def evaluate(temperature):
        buffer[:] = temperature.to("K").magnitude * np.array([1.0, -2.0])
        return {"field": buffer}

    params = dict(temperature=u.Quantity(20, "degC"))
    result = fem.observable_sensitivity(evaluate=evaluate, parameters=params, steps=dict(temperature=1 * u.delta_degC))
    np.testing.assert_allclose(result.nominal["field"], [293.15, -586.30])
    np.testing.assert_allclose(result.derivatives["temperature"]["field"].to("1/K").magnitude, [1, -2])
    with pytest.raises(ValueError):
        fem.observable_sensitivity(evaluate=evaluate, parameters=params, steps=dict(temperature=1.0))
