"""Reference problems for the reusable engineering workflow contracts."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.workflows import PhysicsBlock, connect_physics, AssemblyTemplate, verify_observables


@pytest.mark.parametrize("method", ["newton", "segregated", "anderson"])
def test_plugin(method):
    power = PhysicsBlock(lambda f, *_: 2 / (1 + f["temperature"]), "W", {"temperature": "K"})
    rise = PhysicsBlock(lambda f, old, t, dt: f["load"] if dt is None else old["state"] + dt * (f["load"] - f["state"]), "K", {"load": "W"})
    links = {"A": {"temperature": "B"}, "B": {"load": "A"}}
    system = connect_physics(blocks={"A": power, "B": rise}, links=links)
    initial = {"A": 0.0, "B": 0.0}
    steady = system.solve(initial=initial, method=method)
    assert steady.fields["B"] == pytest.approx(1)
    if method == "newton":
        path = system.evolve(initial=initial, duration=0.5, step=0.1, tolerance=0.01, method=method)
        assert 0 < path[-1].fields["B"] < 1 and path[-1].time == 0.5
    with pytest.raises(ValueError, match="unit"):
        connect_physics(blocks={"A": power, "B": rise}, links={**links, "B": {"load": "B"}})


def test_plugin_transfer():
    meshes = {"laser": fem.rectangle_mesh(size=(1, 1), shape=(12, 11)), "sink": fem.rectangle_mesh(size=(1, 1), shape=(5, 4))}
    source = PhysicsBlock(lambda *_: 3 + meshes["laser"].points[:, 0], "W/m²")
    sink = PhysicsBlock(lambda f, *_: f["flux"], "W/m²", {"flux": "W/m²"}, ("flux",))
    system = connect_physics(blocks={"laser": source, "sink": sink}, links={"sink": {"flux": "laser"}}, meshes=meshes)
    result = system.solve(initial={k: np.zeros(len(m.points)) for k, m in meshes.items()})
    assert meshes["sink"].integral_weights() @ result.fields["sink"] == pytest.approx(3.5)


def test_multiple_targets():
    levels = [1, 2, 4, 8]
    options = dict(levels=levels, spacings=1 / np.array(levels), solve=lambda n: {"power": 10 + 1 / n**2, "defect": 0.1 / n**2})
    report = verify_observables(**options, targets={"power": (0, 0.02), "defect": (0.01, 0)})
    assert report["unresolved"] == ["defect"]
    assert report["estimates"]["defect"]["limit"] == pytest.approx(0)
    assert report["estimates"]["power"]["limit"] == pytest.approx(10)
    with pytest.raises(ValueError):
        verify_observables(**options, targets={"missing": (0, 0.1)})


def test_assembly():
    pytest.importorskip("gmsh")
    recipe = AssemblyTemplate(
        features=[dict(name="lead", op="box", origin=[0, 0, 0], size=["$length", 1, 1]), dict(name="pad", op="box", origin=["$length", 0, 0], size=[1, 1, 1])], parameters={"length": 1}, materials={"lead": 1, "pad": 2}, terminals={"source": ("lead", "-x"), "ground": ("pad", "+x")}, unit=1e-3
    )
    for length in (1, 1.5):
        mesh, sigma, terminals = recipe.build(spacing=0.35, changes={} if length == 1 else {"length": length})
        dc = fem.CurrentSolver(mesh=mesh, conductivity=sigma)
        for key, v in (("source", 1), ("ground", 0)):
            dc.set_voltage(boundary=terminals[key], voltage=v)
        assert dc.solve().dissipated_power == pytest.approx(1e-3 / (length + 0.5), rel=1e-6)
    with pytest.raises(ValueError):
        recipe.build(spacing=0.35, changes={"bad": 1})
