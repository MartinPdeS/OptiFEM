"""Independent checks for circuits, design trade-offs and accuracy control."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import _native
from OptiFEM.laboratory import run_experiment


def test_goal_budget():
    """An insulated unit cube with constant forcing has an exact constant field."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    options = dict(mesh=mesh, diffusion=1, reaction=2, detector=1)
    result = fem.solve_goal(**options, source=6, accuracy="research")
    assert result["passed"] and result["value"] == pytest.approx(3)
    np.testing.assert_allclose(result["field"], 3)
    source = (mesh.points[mesh.cells].mean(1)[:, 0] < 0.5).astype(float)
    options["detector"] = 1 - source
    limited = fem.solve_goal(**options, source=source, max_cells=len(source))
    assert not limited["passed"] and limited["reason"] == "cell limit"
    result = fem.solve_goal(**options, source=source, accuracy="preview")
    assert result["passed"] and len(result["history"]) >= 3
    assert len(result["field"]) == len(result["mesh"].points)
    exact = np.tanh(np.sqrt(2) / 2) / (4 * np.sqrt(2))
    assert result["value"] == pytest.approx(exact, rel=0.05)
    with pytest.raises(ValueError):
        fem.solve_goal(**options, source=source, accuracy="unknown")


def test_broadband_network():
    """The sum over repeated reflections is a geometric series."""
    r = 0.36
    t = 1j * np.sqrt(1 - r * r)
    mirror = np.array([[r, t], [t, r]])
    path = np.exp(1j * np.linspace(0, np.pi, 13))
    network = fem.connect_ports(scattering=[mirror, mirror], links=[(1, 2)], propagation=path[:, None])
    np.testing.assert_allclose(network[:, 1, 0], t * t * path / (1 - r * r * path**2), atol=1e-14)
    np.testing.assert_allclose(np.sum(abs(network) ** 2, axis=1), 1)
    with pytest.raises(ValueError, match="passive"):
        fem.connect_ports(scattering=[mirror, mirror], links=[(1, 2)], propagation=[1.01])
    with pytest.raises(ValueError, match="Singular"):
        fem.connect_ports(scattering=[np.eye(2)] * 2, links=[(1, 2)])


def test_front():
    """Include ties, exclude infeasible candidates and retain trade-offs."""
    losses = np.array([[[0, 1], [1, 1]], [[2, 1], [2, 1]], [[0, 2], [0, 2]], [[0, 0], [0, 0]], [[1, 1], [1, 1]]])
    constraints = np.zeros((5, 2, 1))
    constraints[3, 1] = 1
    front, worst, indices = fem.robust_front(losses=losses, constraints=constraints)
    assert front.tolist() == [0, 2, 4] and indices[0, 0] == 1
    assert worst[0].tolist() == [1, 1]
    result = run_experiment(study="circuit")
    assert any(p["phase"] == result["metrics"]["Recommended (°)"] for p in result["front"])
    assert np.all(np.diff(result["values"]) <= 1e-12)


def test_pattern_reuse():
    """Plan ownership is independent of temporary arrays and rejects stale layouts."""
    cells = np.arange(4).reshape(1, 4)
    indices = np.arange(6).reshape(1, 6)
    plan = _native.EdgePattern(indices[:, ::-1], 6, 1, True)
    args = (np.ones(6), "direct", 1e-10, 32, 8, 1, False, plan)
    local = np.diag(np.arange(1, 7)).reshape(1, 36)
    solution = _native.solve_edges(local, cells, indices[:, ::-1], *args)[0]
    np.testing.assert_allclose(solution, 1 / np.arange(6, 0, -1))
    with pytest.raises(ValueError, match="pattern"):
        _native.solve_edges(local, cells, indices, *args)
    with pytest.raises(ValueError):
        _native.EdgePattern(indices + 1, 6, 1, True)


def test_radiation_momentum():
    """Two transverse rays take different amounts of momentum from a +z beam."""
    result = fem.FreeSpaceResult(
        incident=np.zeros((1, 3)),
        scattered=np.zeros((1, 3)),
        directions=np.array([[1, 0, 0], [-1, 0, 0]]),
        amplitude=np.array([[0, 2j, 0], [0, 1, 0]]),
        weights=np.array([0.5, 1.0]),
        scattering=3,
        absorption=1,
        cell_absorption=np.array([1.0]),
        extinction=4,
        unknowns=1,
        residual=0,
        direction=(0, 0, 1),
        background_index=1.5,
    )
    np.testing.assert_allclose(result.radiation_force(irradiance=299792458.0), [-1.5, 0, 6])
    np.testing.assert_array_equal(result.radiation_force(irradiance=0), np.zeros(3))
    for irradiance in (-1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="irradiance"):
            result.radiation_force(irradiance=irradiance)
