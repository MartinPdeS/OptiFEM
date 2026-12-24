"""Feedback order and parallel independent response tests."""

import pytest
import OptiFEM as fem


@pytest.mark.parametrize("method", ["newton", "segregated"])
def test_feedback(method):
    """Check a reversed declaration against the linear feedback fixed point."""
    outputs = {"signal": lambda fields, *_: fields["temperature"] + fields["bias"], "temperature": lambda fields, *_: fields["power"] * 2, "power": lambda fields, *_: 1 + 0.1 * fields["temperature"], "bias": lambda fields, *_: 3}
    units = dict(signal="V", temperature="K", power="W", bias="V")
    inputs = dict(signal={"temperature": "K", "bias": "V"}, temperature={"power": "W"}, power={"temperature": "K"}, bias={})
    system = fem.CoupledSystem(responses=outputs, dependencies=inputs, units=units, workers=2)
    assert system.stages == (("temperature", "bias"), ("power",), ("signal",))
    result = system.solve(initial=dict.fromkeys(outputs, 0.0), method=method)
    assert result.fields["signal"] == pytest.approx(5.5)
    inputs["power"]["temperature"] = "degC"
    with pytest.raises(ValueError, match="unit"):
        fem.CoupledSystem(responses=outputs, dependencies=inputs, units=units)
