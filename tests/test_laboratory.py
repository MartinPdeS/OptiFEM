"""Reference checks for the digital laboratory studies."""

import json
import numpy as np
import pytest
from OptiFEM.laboratory import catalog, run_experiment


@pytest.mark.parametrize("study", list(catalog()))
def test_study(study):
    """Check default reference values and the suggested experiment."""
    report = run_experiment(study=study)
    metrics = report["metrics"]
    values = report["values"]
    assert len(report["levels"]) == len(values) >= 3
    json.dumps(report, allow_nan=False)
    alternate = run_experiment(study=study, parameters=catalog()[study]["preset"])
    assert metrics != alternate["metrics"]
    if study == "wake":
        frames = np.asarray(report["movie"]["frames"])
        assert frames.shape == (32, 60, 120)
        assert np.all(np.diff(report["movie"]["times"]) > 0)
        assert np.std(frames[-1] - frames[0]) > 1
        assert abs(values[-1] - values[-2]) < 0.1
    elif study == "gpu":
        assert values[-1] == pytest.approx(300 * 60 / 4180, rel=3e-4)
    elif study == "sorting":
        assert alternate["values"][-1] == pytest.approx(-values[-1])
    elif study == "nanothermal":
        assert values[-1] == pytest.approx(metrics["Absorbed (µW)"] * 1e-6 / (4 * np.pi * 0.6 * 15e-9), rel=0.001)
    elif study == "flow_trap":
        assert values[-1] == pytest.approx(6 * np.pi * 0.001 * 60 / 6 * (1 - np.exp(-5)), rel=0.001)
    elif study == "biosensor":
        assert values[-1] == pytest.approx(1550 * 0.12 * 0.01 / 1.33 * (1 - np.exp(-8)), rel=0.001)
    elif study == "bimorph":
        assert values[-1] == pytest.approx((1 - np.cos(157.5 * 0.0004)) * 1e6 / 157.5, rel=1e-6)
    elif study == "spiral":
        assert abs(values[-1] - values[-2]) < abs(values[-2] - values[-3]) / 3
    elif study == "trap":
        assert values[-1] == pytest.approx(metrics["Exact (pN/µm)"], rel=0.001)
        assert np.all(np.diff(report["trajectory"]["x"]) < 0)
        assert alternate["trajectory"]["time_ms"][-1] == pytest.approx(2 * report["trajectory"]["time_ms"][-1])
    elif study == "splitter":
        assert metrics["All ports (%)"] == pytest.approx(100)
        assert values[-1] < values[0] / 100
        assert alternate["metrics"]["Mode 1 (%)"] > 60
    elif study == "ring":
        assert abs(values[-1] - values[-2]) < 0.05
        for result in (report, alternate):
            heat = result["metrics"]
            assert heat["Removed (W/m)"] == pytest.approx(heat["Absorbed (W/m)"] + result["parameters"]["heater"])
        assert metrics["Absorbed (W/m)"] != pytest.approx(alternate["metrics"]["Absorbed (W/m)"])
    elif study == "ensemble":
        assert values[-1] == pytest.approx(metrics["Extinction (nm²)"], rel=0.002)
        k = 2 * np.pi / 532
        alpha = 4 * np.pi * 25**3 * 1.25 / 4.25
        isolated = run_experiment(study=study, parameters={"count": 1})
        assert isolated["metrics"]["Extinction (nm²)"] == pytest.approx(k**4 * alpha**2 / (6 * np.pi) / (1 + (k**3 * alpha / (6 * np.pi)) ** 2))
    elif study == "cavity":
        assert metrics["Transmission (%)"] == pytest.approx(100)
        assert alternate["values"][-1] < values[-1]
        assert abs(values[-1] - values[-2]) < 1e-3
    elif study == "grating":
        image = np.array(next(iter(report["maps"].values())))
        assert np.linspace(-5, 30, image.shape[1])[image.argmax(axis=1)[0]] == pytest.approx(metrics["Phase match (°)"], abs=0.126)
        assert abs(values[-1] - values[-2]) < 0.01
    elif study == "mirror":
        assert values[-1] == pytest.approx(metrics["Linear (nm)"], rel=0.003)
        assert alternate["values"][-1] > 4 * values[-1]
    elif study == "converter":
        matrix = np.array(report["scattering"]["real"]) + 1j * np.array(report["scattering"]["imaginary"])
        np.testing.assert_allclose(matrix.T, matrix, atol=1e-10)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-10)
        assert abs(values[-1] - alternate["values"][-1]) > 1
    elif study == "cooler":
        errors = abs(np.array(values) - metrics["Exact rise (K)"])
        assert min(errors[:-1] / errors[1:]) > 3.95
    elif study == "mzi":
        expected = (np.sqrt(1 + 4 * 0.0039 * 2100 * 4 / 1000) - 1) / (2 * 0.0039)
        assert metrics["Temperature rise (K)"] == pytest.approx(expected)
        assert metrics["Through (%)"] + metrics["Cross (%)"] == pytest.approx(100)
    elif study == "separator":
        assert values[-1] == pytest.approx(metrics["Exact (µm)"], rel=1e-6)
        assert alternate["values"][-1] < values[-1]


@pytest.mark.parametrize("parameters", [{"radius": float("nan")}, {"count": 1.5}, {"count": True}, {"count": 10}, {"pitch": 10}])
def test_invalid_controls(parameters):
    """Reject unsupported controls before allocating a dipole system."""
    with pytest.raises(ValueError):
        run_experiment(study="ensemble", parameters=parameters)


def test_detector_scaling():
    """Power is linear and returned reports cannot modify cached flow data."""
    first = run_experiment(study="sheath")
    first["channel"]["widths"][0] = None
    second = run_experiment(study="sheath", parameters={"power": 2})
    np.testing.assert_allclose(second["channel"]["signal"], 2 * np.asarray(first["channel"]["signal"]))
    assert second["channel"]["widths"][0] is not None
    assert second["channel"]["points"] == first["channel"]["points"]
