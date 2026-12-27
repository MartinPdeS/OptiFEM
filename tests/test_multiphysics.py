"""Steady multiphysics controls with SI inputs and independent references."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("order", [1, 2])
def test_mixed_thermal(dimension, order):
    """Check a slab with inward flux on the left and convection on the right."""
    mesh = fem.rectangle_mesh(size=(0.002, 0.001), shape=(8, 4)) if dimension == 2 else fem.box_mesh(size=(0.002, 0.001, 0.003), shape=(5, 3, 4))
    if order == 2:
        mesh = mesh.quadratic()
    thermal = fem.ThermalSolver(mesh=mesh, conductivity=2, workers=2)
    thermal.set_neumann(boundary="x_min", flux=2000)
    thermal.set_robin(boundary="x_max", coefficient=100, ambient=300)
    result = thermal.solve()
    np.testing.assert_allclose(result.temperature, 322 - 1000 * mesh.points[:, 0], atol=2e-9, rtol=0)
    np.testing.assert_allclose(result.flux[:, 0], 2000, rtol=1e-9)
    np.testing.assert_allclose(result.flux[:, 1:], 0, atol=2e-6)
    assert result.residual < 1e-9
    if order == 2:
        pytest.importorskip("plotly")
        assert result.plot(quantity="flux").data[0].intensitymode == "cell"


def test_generated_heat_convergence():
    """The P1 element mean error for constant heating scales as squared spacing."""
    errors = []
    for divisions in (4, 8, 16):
        mesh = fem.rectangle_mesh(size=(1, 0.5), shape=(divisions, divisions // 2))
        solver = fem.ThermalSolver(mesh=mesh, conductivity=2)
        solver.set_temperature(boundary="x_min", temperature=300)
        solver.set_temperature(boundary="x_max", temperature=300)
        solver.add_heat_source(power_density=16)
        result = solver.solve()
        errors.append(abs(np.average(result.cell_values, weights=mesh.measures) - (300 + 16 / 24)))
        np.testing.assert_allclose(result.reactions.sum(), -8, atol=1e-9)
    np.testing.assert_allclose(np.array(errors[:-1]) / errors[1:], 4, rtol=1e-7)


def test_quadratic_source_and_energy():
    """P2 potential x(1-x) has mean squared gradient 1/3 on the unit square."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(4, 4)).quadratic()
    solver = fem.CurrentSolver(mesh=mesh, conductivity=3)
    for boundary in ("x_min", "x_max"):
        solver.set_voltage(boundary=boundary, voltage=0)
    solver.add_source(density=6)
    current = solver.solve()
    x = mesh.points[:, 0]
    np.testing.assert_allclose(current.potential, x * (1 - x), atol=1e-13)
    np.testing.assert_allclose(current.dissipated_power, 1, rtol=1e-12)
    assert np.sum(3 * current.gradient[:, 0] ** 2 * mesh.measures) < 0.995


def test_electrostatic_capacitor():
    """Compare displacement and electrode charges in a two-dielectric capacitor."""
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(8, 4))
    x = mesh.points[mesh.cells, 0].mean(axis=1)
    epsilon = np.where(x < 1e-6, 2.0, 4.0)
    solver = fem.ElectrostaticSolver(mesh=mesh, permittivity=epsilon)
    solver.set_voltage(boundary="x_min", voltage=3)
    solver.set_voltage(boundary="x_max", voltage=0)
    field = solver.solve()
    np.testing.assert_allclose(field.electric_field[:, 0], 4e6 / epsilon, rtol=1e-12)
    np.testing.assert_allclose(field.flux[:, 0], 4e6 * 8.8541878188e-12, rtol=1e-12, atol=0)
    np.testing.assert_allclose(field.reactions[mesh.points[:, 0] == 0].sum(), 4 * 8.8541878188e-12, rtol=1e-12, atol=0)
    with pytest.raises(ValueError):
        _ = field.joule_heating


def test_electrothermal_power():
    """A uniform resistor must deliver VI to the thermal sink."""
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(10, 5)).quadratic()
    electrical = fem.CurrentSolver(mesh=mesh, conductivity=4)
    electrical.set_voltage(boundary="x_min", voltage=5)
    electrical.set_voltage(boundary="x_max", voltage=0)
    current = electrical.solve()
    np.testing.assert_allclose(current.dissipated_power, 50, rtol=1e-12)
    np.testing.assert_allclose(current.potential @ current.reactions, 50, rtol=1e-12)
    thermal = fem.ThermalSolver(mesh=mesh, conductivity=2)
    thermal.set_temperature(boundary="y_min", temperature=300)
    thermal.add_joule_heating(current=current)
    heat = thermal.solve()
    np.testing.assert_allclose(heat.temperature.max(), 306.25, atol=1e-9, rtol=0)
    np.testing.assert_allclose(heat.reactions.sum(), -50, atol=1e-9)
    with pytest.raises(ValueError, match="matching"):
        fem.ThermalSolver(mesh=fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(10, 5)), conductivity=1).add_joule_heating(current=current)


def test_combined_bias():
    """The analytic TE10 index uses the perturbed yy permittivity."""
    tensor = np.zeros((6, 3))
    tensor[1, 0] = 30e-12
    material = fem.MultiphysicsMaterial(optical=1.5, thermal=fem.ThermalProperties(conductivity=2, thermo_optic_coefficient=1e-4, reference_temperature=300), electrical=fem.ElectricalProperties(relative_permittivity=3, conductivity=1, pockels=tensor))
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=material, resolution=12)
    section = guide.mesh()
    voltage = fem.ElectrostaticSolver(mesh=section)
    voltage.set_voltage(boundary="x_min", voltage=2)
    voltage.set_voltage(boundary="x_max", voltage=0)
    bias = voltage.solve()
    thermal = fem.ThermalSolver(mesh=section)
    thermal.set_temperature(boundary="all", temperature=310)
    heat = thermal.solve()
    expected = 1 / (1 / 1.501**2 + 30e-12 * 1e6)
    options = dict(temperature=heat, electric_field=bias)
    epsilon = section.permittivity(wavelength=1.55e-6, **options)
    np.testing.assert_allclose(epsilon[:, 1, 1], expected, atol=1e-12, rtol=0)
    waves = np.array([1.54e-6, 1.55e-6])
    results = guide.sweep(wavelengths=waves, target_index=1.45, order=2, warm_start=True, **options)
    np.testing.assert_allclose([r.effective_indices[0] for r in results], np.sqrt(expected - (waves / 4e-6) ** 2), atol=5e-8, rtol=0)
    np.testing.assert_allclose(section.refractive_index(wavelength=1.55e-6, temperature=heat), 1.501)
    with pytest.raises(ValueError, match="matching"):
        guide.solve(wavelength=1.55e-6, target_index=1.45, resolution=16, **options)


def test_rotated_tensor_and_region_selection():
    """Check off-diagonal coupling in a single region with a rotated thermal tensor."""
    optical = fem.AnisotropicMaterial.uniaxial(ordinary_index=1.5, extraordinary_index=1.6, optical_axis=(1, 1, 0))
    tensor = np.zeros((3, 3, 3))
    tensor[1, 2, 1] = tensor[2, 1, 1] = 7e-12
    core = fem.MultiphysicsMaterial(optical=optical, thermal=fem.ThermalProperties(conductivity=4, thermo_optic_coefficient=1e-4, reference_temperature=300), electrical=fem.ElectricalProperties(pockels=tensor))
    mesh = fem.geometries.StripWaveguide(size=(2e-6, 1e-6), width=1e-6, height=0.5e-6, core=core, background=1.4, resolution=8).mesh()
    solver = fem.ThermalSolver(mesh=mesh, conductivity={"background": 1, "strip": 4})
    solver.set_temperature(boundary="all", temperature=300)
    solver.add_heat_source(region="strip", power_density=1e12)
    np.testing.assert_allclose(solver.solve().reactions.sum(), -0.5, atol=1e-9)
    data = mesh.permittivity(wavelength=1.55e-6, temperature=310, electric_field=[0, 1e6])
    np.testing.assert_allclose(np.linalg.inv(data[mesh.labels == 1])[:, 1, 2], 7e-6, rtol=1e-10, atol=0)
    np.testing.assert_allclose(data[mesh.labels == 0, 0, 0], 1.4**2)
    assert np.all(data[mesh.labels == 1, 0, 1].real > 0)


def test_disconnected_and_invalid_inputs():
    """Check singular components, missing data and conflicting constraints."""
    mesh = fem.FunctionSpace(points=[[0, 0], [1, 0], [0, 1], [2, 0], [3, 0], [3, 1]], cells=[[0, 1, 2], [3, 4, 5]])
    thermal = fem.ThermalSolver(mesh=mesh, conductivity=2)
    thermal.set_temperature(boundary="x_min", temperature=300)
    with pytest.raises(ValueError, match="component"):
        thermal.solve()
    with pytest.raises(ValueError):
        thermal.set_temperature(boundary="y_min", temperature=298)
    with pytest.raises(ValueError):
        thermal.set_neumann(boundary=[-1], flux=20)
    with pytest.raises(ValueError):
        thermal.set_robin(boundary="all", coefficient=-2, ambient=298)
    with pytest.raises(ValueError):
        fem.ElectrostaticSolver(mesh=mesh, permittivity=0)
    with pytest.raises(ValueError):
        fem.ElectricalProperties(pockels=np.ones((3, 6)))
    with pytest.raises(ValueError):
        fem.CurrentSolver(mesh=mesh)


def test_shared_solver():
    """Native calls on a fixed configuration produce independent results."""
    mesh = fem.fiber_mesh(core_radius=1, outer_radius=2, resolution=3, order=2)
    thermal = fem.ThermalSolver(mesh=mesh, conductivity=np.ones(len(mesh.cells))[::-1])
    thermal.set_temperature(boundary="all", temperature=300)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [future.result() for future in [pool.submit(thermal.solve) for _ in range(2)]]
    first.values[0] = 0
    np.testing.assert_allclose(second.values, 300, rtol=1e-11)
    np.testing.assert_allclose(second.gradient, 0, atol=1e-9)


def test_peak_temperature_refinement():
    """P1 peak temperature converges while the integrated sink power stays fixed."""
    errors = []
    for divisions in (5, 10, 20):
        space = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(2 * divisions, divisions))
        heat = fem.ThermalSolver(mesh=space, conductivity=2)
        heat.set_temperature(boundary="y_min", temperature=300)
        heat.add_heat_source(power_density=25e12)
        result = heat.solve()
        errors.append(abs(result.temperature.max() - 306.25))
        np.testing.assert_allclose(result.reactions.sum(), -50, atol=1e-8, rtol=0)
    assert np.all(np.diff(errors) < 0) and errors[-1] < 0.01


def test_transient_heat_balance():
    """Recover a steady flux and film solution and conserve insulated energy."""
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(8, 4))
    thermal = fem.ThermalSolver(mesh=mesh, conductivity=2)
    capacity = np.linspace(1e6, 2e6, len(mesh.cells))
    problem = thermal.transient_problem(heat_capacity=capacity)
    initial = 300 + 50 * mesh.points[:, 0] / 2e-6
    weights = mesh.integral_weights(coefficient=capacity)
    for state in problem.integrate(initial=initial, times=[0, 1e-9, 1e-8], theta=0.5):
        np.testing.assert_allclose(weights @ state.values, weights @ initial, rtol=1e-12)
    thermal.set_neumann(boundary="x_min", flux=1e6)
    thermal.set_robin(boundary="x_max", coefficient=1e5, ambient=300)
    thermal.add_heat_source(power_density=1e12)
    np.testing.assert_allclose(thermal.transient_problem(heat_capacity=capacity).solve().values, thermal.solve().values, rtol=1e-10)
    with pytest.raises(ValueError, match="positive"):
        thermal.transient_problem(heat_capacity=0)


@pytest.mark.parametrize("backend", [None, "cpu"])
def test_repeated_loads(backend, monkeypatch):
    """Reuse the matrix across loads and rebuild it when conductivity changes."""
    mesh = fem.rectangle_mesh(size=(2, 1), shape=(16, 8))
    heat = fem.ThermalSolver(mesh=mesh, conductivity=2)
    heat.set_temperature(boundary="x_min", temperature=300)
    factors = []
    original = fem.SparseMatrix.factorize

    def record(matrix, **options):
        """Count actual setup operations."""
        factors.append(options)
        return original(matrix, **options)

    monkeypatch.setattr(fem.SparseMatrix, "factorize", record)
    for conductivity, flux in ((2, 2), (2, 3), (4, 3)):
        heat.coefficient.fill(conductivity)
        heat.set_neumann(boundary="x_max", flux=flux)
        field = heat.solve(backend=backend, reuse=True, preconditioner="amg" if backend else "auto")
        np.testing.assert_allclose(field.values, 300 + flux * mesh.points[:, 0] / conductivity, atol=2e-8, rtol=0)
    assert len(factors) == 2


def test_boundary_error():
    """Detect an incorrect rescaling independently of free-node residuals."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(5, 5))
    solver = fem.ThermalSolver(mesh=mesh, conductivity=1)
    assert solver.boundary_error(values=np.zeros(len(mesh.points))) is None
    solver.set_dirichlet(boundary="x_min", value=300)
    solution = solver.solve()
    assert solver.boundary_error(values=solution.values) < 1e-10
    assert solver.boundary_error(values=solution.values * 2, scale=2) < 1e-10
    assert solver.boundary_error(values=solution.values + 2) == pytest.approx(2)
