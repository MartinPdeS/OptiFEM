"""Constructive waveguide geometry and preset-free Studio studies."""

import numpy as np
import pytest
from OptiFEM.builder import calculate
from OptiFEM.waveguide import Waveguide
from OptiFEM.studio import create_app


@pytest.mark.parametrize(("operation", "expected"), [("union", 3), ("intersect", 1), ("subtract", 1), ("layer", 1)])
def test_overlapping_layers(operation, expected):
    """Integrate two overlapping strips in a third underlying material."""
    guide = Waveguide(size=(4, 2), background=1, resolution=8)
    guide.add_rectangle(name="base", width=4, height=2, material=1.44)
    guide.add_rectangle(name="left", width=2, height=1, position=(-0.5, 0), material=2)
    guide.add_rectangle(name="right", width=2, height=1, position=(0.5, 0), material=3)
    section = guide.mesh(region_operations=["layer", "layer", operation])
    vertices = section.space.points[section.space.cells]
    areas = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / 2
    assert areas[section.labels == 2].sum() == pytest.approx(expected)
    assert areas[section.labels == 3].sum() == pytest.approx(2 if operation == "layer" else 0)
    assert not np.any(section.labels == 0)
    if operation == "layer":
        np.testing.assert_array_equal(section.labels, guide.mesh().labels)


@pytest.fixture
def blank_project():
    """Uniform 2 µm by 1 µm domain with a conductive background."""
    fixed = dict(type="fixed", value=0)
    free = dict(type="free", value=0)
    return dict(
        format=2,
        w=2,
        h=1,
        bg=dict(n=1.5, k=2, sigma=4, eps=3, dn=1e-4, r=0, q=0),
        items=[],
        study=dict(res=12, order=2, count=1, wavelength=1550, target=1.45),
        physics=dict(electric="current", heat=True, optical=True),
        bc=dict(electric=[dict(type="fixed", value=2), fixed, free, free], heat=[free, free, dict(type="fixed", value=293.15), free], left=None, bottom=None),
    )


def test_editor_voltage_scaling(blank_project):
    """Doubling bias quadruples Joule power and raises the optical index."""
    mesh = calculate(project=blank_project, solve=False)
    assert mesh["fields"] == []
    metrics = []
    for voltage in (2, 4):
        blank_project["bc"]["electric"][0]["value"] = voltage
        result = calculate(project=blank_project, solve=True)
        assert result["cells"] == mesh["cells"]
        assert all(len(field["values"]) == len(mesh["cells"]) for field in result["fields"])
        values = dict(result["metrics"])
        assert float(values["Joule power"].split()[0]) == pytest.approx(2 * voltage**2)
        metrics.append(values)
    assert float(metrics[1]["Mode 1 · Re(nₑff)"]) > float(metrics[0]["Mode 1 · Re(nₑff)"])


def test_builder_routes(blank_project):
    """Load an empty canvas, open examples and solve an actual drawing."""
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("plotly")
    from fastapi.testclient import TestClient

    client = TestClient(create_app())
    assert b"/assets/app.js" in client.get("/").content
    assert client.get("/examples").status_code == 200
    blank_project["physics"] = dict(optical=False, electric="static", heat=False)
    blank_project["items"] = [dict(kind="circle", w=0.4, h=0.4, x=0, y=0, op="layer", mat=blank_project["bg"])]
    result = client.post("/api/section/solve", json=blank_project).json()
    with client.websocket_connect("/api/run") as socket:
        socket.send_json({"action": "solve", "project": blank_project})
        assert socket.receive_json()["stage"] == "Generating mesh"
        assert socket.receive_json()["stage"] == "Electrical field"
        assert socket.receive_json()["result"]["observables"] == result["observables"]
        assert socket.receive()["type"] == "websocket.close"
    assert result["observables"][0][1] == pytest.approx(1e6)
    assert set(result["labels"]) == {0, 1}
    np.testing.assert_allclose(result["fields"][1]["values"], 1e6, rtol=1e-9)
    blank_project["items"][0]["x"] = 1
    assert client.post("/api/section/mesh", json=blank_project).status_code == 400
    blank_project["items"][0].update(x=0, op="union")
    assert client.post("/api/section/mesh", json=blank_project).status_code == 400


def test_studio_field_samples(blank_project):
    """Recover normalized centroid intensity from the exported E phasors."""
    blank_project["physics"] = dict(optical=True, electric="off", heat=False)
    blank_project["bg"]["tensor"] = np.diag([2.25, 2.24, 2.25]).tolist()
    stages = []
    out = calculate(project=blank_project, solve=True, progress=lambda *, stage: stages.append(stage))
    assert len([stage for stage in stages if "residual" in stage]) == len(out["diagnostics"]["residuals"])
    phasors = np.asarray(out["phasors"][0])
    assert phasors.shape == (len(out["cells"]), 12)
    np.testing.assert_allclose(np.sum(phasors[:, :6] ** 2, axis=1), out["fields"][0]["values"])
    assert 0 < min(out["quality"]) <= max(out["quality"]) <= 1 + 1e-12
    assert out["diagnostics"]["unknowns"] > 0
    assert out["diagnostics"]["residuals"][-1] < 1e-6
    blank_project["bg"]["tensor"][0][0] = -1
    with pytest.raises(ValueError, match="positive definite"):
        calculate(project=blank_project, solve=True)
