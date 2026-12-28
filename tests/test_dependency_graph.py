"""Feedback order and parallel independent response tests."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("method", ["newton", "segregated", "newton_krylov", "anderson"])
def test_feedback(method):
    """Check a reversed declaration against the linear feedback fixed point."""
    outputs = {"signal": lambda fields, *_: fields["temperature"] + fields["bias"], "temperature": lambda fields, *_: fields["power"] * 2, "power": lambda fields, *_: 1 + 0.1 * fields["temperature"], "bias": lambda fields, *_: 3}
    units = dict(signal="V", temperature="K", power="W", bias="V")
    inputs = dict(signal={"temperature": "K", "bias": "V"}, temperature={"power": "W"}, power={"temperature": "K"}, bias={})
    system = fem.CoupledSystem(responses=outputs, dependencies=inputs, units=units, workers=2)
    assert system.stages == (("temperature", "bias"), ("power",), ("signal",))
    initial = dict.fromkeys(outputs, 0.0)
    for invalid in ({"temperature": 0.01}, dict.fromkeys(outputs, True), dict.fromkeys(outputs, np.nan)):
        with pytest.raises(ValueError, match="tolerances"):
            system.solve(initial=initial, method=method, atol=invalid)
    result = system.solve(initial=initial, method=method, atol=dict.fromkeys(outputs, 1e-10) | {"temperature": 1e-8}, rtol=dict.fromkeys(outputs, 1e-8))
    assert result.fields["signal"] == pytest.approx(5.5)
    inputs["power"]["temperature"] = "degC"
    with pytest.raises(ValueError, match="unit"):
        fem.CoupledSystem(responses=outputs, dependencies=inputs, units=units)


def test_conservative_coupling():
    """Preserve power when thermal and optical nodes do not coincide."""
    optical = fem.rectangle_mesh(size=(1, 1), shape=(13, 11))
    thermal = fem.rectangle_mesh(size=(1, 1), shape=(6, 7))
    source = 3 + optical.points[:, 0]
    system = fem.CoupledSystem(responses={"light": lambda *_: source, "heat": lambda fields, *_: fields["light"]}, meshes={"light": optical, "heat": thermal}, units={"light": "W/m²", "heat": "W/m²"}, dependencies={"light": {}, "heat": {"light": "W/m²"}}, conservative=[("light", "heat")])
    result = system.solve(initial={"light": np.zeros_like(source), "heat": np.zeros(len(thermal.points))})
    assert thermal.integral_weights() @ result.fields["heat"] == pytest.approx(3.5)
