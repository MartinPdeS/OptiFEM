"""Analytical AC, thermal and mechanical fields and fluid traction checks."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.field_loads import ac_conduction, wall_load


def test_layered_ac():
    """Two equal dielectric layers in series with different loss angles."""
    mesh = fem.box_mesh(size=(2, 1, 1), shape=(5, 3, 3))
    right = mesh.points[mesh.cells, 0].mean(1) > 1
    voltage = 2 - 3j
    options = dict(mesh=mesh, frequency=1 / (2 * np.pi), conductivity=np.where(right, 1, 0), permittivity=np.where(right, 2, 1), loss_tangent=0.1, terminals={"x_min": 0, "x_max": voltage})
    result = ac_conduction(**options)
    current = voltage / (1 / (0.1 + 1j) + 1 / (1.2 + 2j))
    np.testing.assert_allclose(result.currents["x_max"], current, rtol=1e-11)
    assert abs(sum(result.currents.values())) < 1e-11
    np.testing.assert_allclose(result.complex_power, voltage * current.conjugate() / 2)
    assert result.heating @ mesh.measures == pytest.approx(result.complex_power.real)
    with pytest.raises(ValueError):
        ac_conduction(**{**options, "loss_tangent": -0.1})
    with pytest.raises(ValueError):
        ac_conduction(**{**options, "terminals": {"x_min": 0, "y_max": 1}})


def test_heated_bar():
    """Uniform 2 W/m³ heating, fixed left end, insulated elsewhere."""
    errors = []
    for n in (3, 5, 9):
        mesh = fem.box_mesh(size=(1, 1, 1), shape=(n, n, n))
        ac = ac_conduction(mesh=mesh, frequency=1e5, conductivity=1, permittivity=1e-10, terminals={"x_min": 0, "x_max": 2})
        thermal = ac.heat(conductivity=1, temperatures={"x_min": 300})
        x = mesh.points[:, 0]
        errors.append(np.sqrt(np.mean((thermal.temperature - 300 - x * (2 - x)) ** 2)))
        assert ac.heating @ mesh.measures == pytest.approx(2)
    print("RMS K", errors)
    assert errors[-1] < 0.004 and np.all(np.diff(errors) < 0)


@pytest.mark.parametrize("method", ["direct", "cg"])
def test_wall_to_bar(method):
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    solid = fem.FunctionSpace(points=mesh.points + [0, 1, 0], cells=mesh.cells)
    x, y, _ = mesh.points.T
    flow = fem.FlowResult(velocity=np.column_stack([2 * y, 0 * y, 0 * y]), pressure=4 + 6 * x, divergence=np.zeros(len(mesh.cells)), history=())
    wall = wall_load(mesh=mesh, flow=flow, viscosity=2, face="y_max", outside_pressure=1)
    forces = wall.transfer(solid=solid, face="y_min")
    np.testing.assert_allclose(forces.sum(0), [-4, 6, 0], atol=1e-12)
    np.testing.assert_allclose(np.cross(solid.points, forces).sum(0), [-3, -2, 7.5], atol=1e-12)
    np.testing.assert_allclose(wall.shear[:, 0], -4)
    bar = fem.ElasticSolid(space=solid, young=1e5, poisson=0, clamp="y_max", method=method)
    result = bar.solve(nodal_force=forces, body_force=[0, -2, 0])
    np.testing.assert_allclose(result.reactions.sum(0), [4, -4, 0], atol=1e-7)
    with pytest.raises(ValueError):
        wall.transfer(solid=solid, face="y_max")
    with pytest.raises(ValueError):
        bar.solve(nodal_force=[0, 1, 0])


@pytest.mark.parametrize("streamline", [False, True])
def test_brinkman(streamline):
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(7, 7))
    nodes = np.unique(mesh.boundary_facets)
    options = dict(mesh=mesh, viscosity=1, density=1, boundary_velocity=np.tile([0.75, 0], (len(nodes), 1)), streamline=streamline)
    drag = 1 + mesh.points[mesh.cells, 0].mean(1)
    solution = fem.laminar_flow(**options, porous_drag=drag, force=drag[:, None] * [0.75, 0])
    np.testing.assert_allclose(solution.velocity[:, 0], 0.75, atol=1e-9)
    np.testing.assert_allclose(solution.pressure, 0, atol=1e-8)
    with pytest.raises(ValueError):
        fem.laminar_flow(**options, porous_drag=-1)


def test_porous_channel():
    """Brinkman profile with unit viscosity and a 9 Pa/m driving gradient."""
    errors = []
    for n in (5, 9, 17):
        mesh = fem.rectangle_mesh(size=(1, 1), shape=(n, n))
        y = mesh.points[:, 1]
        exact = 1 - np.cosh(3 * (y - 0.5)) / np.cosh(1.5)
        b = np.unique(mesh.boundary_facets)
        result = fem.laminar_flow(mesh=mesh, viscosity=1, density=1, boundary_velocity=np.column_stack([exact[b], 0 * y[b]]), porous_drag=9, force=[9, 0])
        errors.append(np.sqrt(np.mean((result.velocity[:, 0] - exact) ** 2)))
    assert errors[-1] < 0.002 and np.all(np.diff(errors) < 0)


def test_combined_loading():
    """Actual flow, thermal and mechanical solves with a common interface."""
    from OptiFEM.field_loads import thermal_stress

    fluid = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    boundary = np.unique(fluid.boundary_facets)
    velocity = np.zeros_like(fluid.points)
    velocity[:, 0] = 1 - fluid.points[:, 1]
    result = fem.laminar_flow(mesh=fluid, viscosity=2, density=1, boundary_velocity=velocity[boundary])
    wall = wall_load(mesh=fluid, flow=result, face="y_max", viscosity=2)
    mesh = fem.FunctionSpace(points=fluid.points + [0, 1, 0], cells=fluid.cells)
    solid = fem.ElasticSolid(space=mesh, young=1e6, poisson=0.25, clamp="x_min")
    ac = ac_conduction(mesh=mesh, frequency=1e4, permittivity=1e-10, conductivity=1, terminals={"x_min": 0, "x_max": 2})
    thermal = ac.heat(conductivity=1, temperatures={"x_min": 300})
    assert thermal.reactions.sum() == pytest.approx(-2, abs=1e-9)
    response = thermal_stress(solid=solid, thermal=thermal, reference=300, expansion=1e-5, wall=wall, face="y_min")
    np.testing.assert_allclose(response.reactions.sum(0), [-2, 0, 0], atol=1e-7)
    hot = solid.solve(temperature_change=thermal.cell_values - 300, expansion=1e-5)
    loaded = solid.solve(nodal_force=wall.transfer(solid=mesh, face="y_min"))
    np.testing.assert_allclose(response.displacement, hot.displacement + loaded.displacement, atol=1e-14)
    assert np.linalg.norm(hot.displacement) > 0


def test_body_force_extension():
    """Clamped bar under axial volume loading, exact quadratic tip displacement."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(9, 4, 4))
    bar = fem.ElasticSolid(space=mesh, young=1e6, poisson=0, clamp="x_min")
    loaded = bar.solve(body_force=[2, 0, 0])
    tip = loaded.displacement[mesh.points[:, 0] == 1, 0]
    assert np.mean(tip) == pytest.approx(1e-6, rel=0.01)
    np.testing.assert_allclose(loaded.reactions.sum(0), [-2, 0, 0], atol=1e-10)
