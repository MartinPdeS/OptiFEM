"""Independent analytical controls for feedback and Maxwell workflows."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("method", ["newton", "segregated", "anderson", "newton_krylov"])
def test_coupled(method):
    """Fixed voltage heating with R = 1 + T gives T(1 + T) = 2."""
    system = fem.CoupledSystem(responses={"power": lambda fields, *_: 2 / (1 + fields["rise"]), "rise": lambda fields, *_: fields["power"]})
    state = system.solve(initial={"rise": 0, "power": 0}, method=method, rtol=1e-9)
    np.testing.assert_allclose(list(state.fields.values()), 1, atol=2e-9)
    assert max(state.history[-1].values()) <= 1
    with pytest.raises(RuntimeError):
        system.solve(initial={"rise": 0, "power": 0}, iterations=1)


def test_adaptive():
    """Compare adaptive implicit Euler to an exact exponential decay."""
    system = fem.CoupledSystem(responses={"u": lambda fields, old, t, dt: old["u"] - dt * fields["u"]})
    errors = []
    for tolerance in (1e-2, 1e-3, 1e-4):
        path = system.evolve(initial={"u": 1}, duration=1, step=1, tolerance=tolerance, method="newton")
        assert path[-1].time == 1 and path[0].time < 1
        errors.append(abs(path[-1].fields["u"] - np.exp(-1)))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.002


@pytest.mark.parametrize("dimension", [2, 3])
def test_transfer(dimension):
    """Affine reproduction and virtual work across nonnested grids."""
    factory = fem.rectangle_mesh if dimension == 2 else fem.box_mesh
    source = factory(size=[1] * dimension, shape=[5] * dimension)
    target = factory(size=[1] * dimension, shape=[7] * dimension)
    transfer = fem.FieldTransfer(source=source, target=target)
    field = 1 + 2j * source.points
    loads = np.sin(3 * target.points)
    density = transfer.conservative_density(values=loads)
    for basis, sample in [(np.ones(len(field)), np.ones(len(loads))), (source.points[:, 0], target.points[:, 0])]:
        np.testing.assert_allclose((source.integral_weights() * basis) @ density, (target.integral_weights() * sample) @ loads, atol=1e-14)
    projected = transfer.apply(values=field)
    np.testing.assert_allclose(projected, 1 + 2j * target.points)
    np.testing.assert_allclose(np.vdot(projected, loads), np.vdot(field, transfer.transpose(loads=loads)))
    with pytest.raises(ValueError, match="outside"):
        fem.FieldTransfer(source=source, target=factory(size=[2] * dimension, shape=[3] * dimension))


def test_cavity():
    """PEC Ez(1,1) and Hz(1,0) in a 2 by 1 micrometre rectangle."""
    epsilon = 2 + 0.02j
    exact = 299792458 * 1e6 * np.sqrt(1.25 / epsilon) / 2
    errors = []
    for n in (6, 10, 16):
        mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(n, n))
        mode = fem.PlanarMaxwell(mesh=mesh, permittivity=epsilon).solve(count=1)
        magnetic = fem.PlanarMaxwell(mesh=mesh, polarization="Hz", permittivity=np.diag([2, 4])).solve(count=1)
        errors.append([abs(mode.frequency[0] / exact - 1), abs(magnetic.frequency[0] / (299792458 * 1e6 / 8) - 1)])
        assert mode.quality[0] == pytest.approx(-exact.real / (2 * exact.imag), rel=1e-9)
        assert mode.residual[0] < 1e-10
        assert np.all(mode.fields[mesh.boundary_facets] == 0)
    assert np.all(np.diff(errors, axis=0) < 0)
    assert max(errors[-1]) < 0.006


def test_bloch():
    """The first empty-lattice branch follows the light cone."""
    mesh = fem.rectangle_mesh(size=(2, 1), shape=(10, 9))
    problem = fem.PlanarMaxwell(mesh=mesh, permittivity=2.25)
    k = np.array([[0, 0], [0.4, -0.8], [0.9, 0.2], [-0.9, -0.2]])
    bands = problem.bands(wavevectors=k, count=2)
    np.testing.assert_allclose(bands[:, 0], 299792458 * np.linalg.norm(k, axis=1) / (3 * np.pi), rtol=0.003, atol=1e-3)
    np.testing.assert_allclose(bands[-1], bands[-2])
    mode = problem.solve(wavevector=k[1], count=1)
    for axis, length in enumerate((2, 1)):
        first = mode.fields[mesh.points[:, axis] == 0]
        last = mode.fields[mesh.points[:, axis] == length]
        np.testing.assert_allclose(last, first * np.exp(1j * k[1, axis] * length), atol=1e-10)


def test_dispersion():
    """At resonance the oscillator adds only loss. Check the Drude limit separately."""
    omega = 2 * np.pi * 299792458 / 1e-6
    assert fem.drude_lorentz(wavelength=1e-6, oscillators=[(2, omega, omega / 5)]) == pytest.approx(1 + 10j)
    assert fem.drude_lorentz(wavelength=1e-6, plasma=2 * omega, damping=omega) == pytest.approx(-1 + 2j)


def test_modal_network():
    """Compare cascaded matched guide sections with exact TE propagation."""
    mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
    modes = fem.MaxwellSolver(space=mesh, order=2).solve(wavelength=1.55e-6, target_index=1.43, count=1, refractive_index=1.5)
    section = fem.eigenmode_expansion(sections=[modes], lengths=[1e-6])
    response = fem.connect_ports(scattering=[section.scattering] * 2, links=[(1, 2)])
    beta = np.sqrt((2 * np.pi * 1.5 / 1.55e-6) ** 2 - (np.pi / 2e-6) ** 2)
    np.testing.assert_allclose(response, [[0, np.exp(2j * beta * 1e-6)], [np.exp(2j * beta * 1e-6), 0]], atol=0.001)
    with pytest.raises(ValueError):
        fem.connect_ports(scattering=[response], links=[(0, 0)])


def test_dipole():
    """A displaced y dipole has a transverse null and signed propagation phase."""
    rays = np.array([[1, 0, 0], [0, 1, 0], [-1, 0, 0]])
    field = fem.polarization_far_field(locations=[[0.125, 0, 0]], moments=[[0, 1, 0]], directions=rays, wavelength=1, background_index=2)
    np.testing.assert_allclose(field, [[0, -1j * np.pi, 0], [0, 0, 0], [0, 1j * np.pi, 0]], atol=1e-13)


def test_thermal_loop():
    """Compare zero feedback with a single scattering solve and test nonlinear closure."""
    mesh = fem.box_mesh(size=[2e-6] * 3, shape=[7] * 3)
    mask = np.max(abs(mesh.points[mesh.cells].mean(1) - 1e-6), axis=1) < 0.27e-6
    index = np.where(mask, 1.3 + 0.04j, 1)
    settings = dict(mesh=mesh, pml_depth=2e-6 / 6, wavelength=1e-6, angular_order=6)
    reference = fem.solve_scattering_3d(**settings, permittivity=index**2)
    cold = fem.solve_photothermal(**settings, index=index, conductivity=1.5, irradiance=2e9)
    assert cold.defects == (0.0,)
    assert -cold.temperature.reactions.sum() == pytest.approx(reference.absorption * 2e9, rel=1e-6)
    warm = fem.solve_photothermal(**settings, index=index, conductivity=1.5, irradiance=2e9, thermo_optic=mask * 1e-4, expansion=1e-5, strain_optic=mask * -0.5, thermal_slope=1e-3)
    assert warm.defects[-1] < 1e-7 < warm.defects[0]
    assert warm.temperature.values.max() < cold.temperature.values.max()
    strain = fem.AffineElements(space=warm.temperature.space).divergence(values=warm.deformation.displacement)
    expected = mask[warm.physical] * ((warm.temperature.cell_values - 293.15) * 1e-4 - 0.5 * strain)
    np.testing.assert_allclose((warm.index - index)[warm.physical], expected, atol=1e-7)


@pytest.mark.parametrize("method", ["newton", "segregated", "anderson", "newton_krylov"])
def test_nodal_feedback(method):
    """Exchange real temperatures and complex wave amplitudes automatically."""
    optical = fem.rectangle_mesh(size=(1, 1), shape=(4, 4))
    thermal = fem.rectangle_mesh(size=(1, 1), shape=(3, 3))
    model = fem.CoupledSystem(meshes={"u": optical, "t": thermal}, responses={"u": lambda fields, *args: 1 + 0.1j * fields["t"], "t": lambda fields, *args: 2 + thermal.points[:, 0] + fields["u"].imag})
    state = model.solve(initial={"u": np.zeros(len(optical.points), complex), "t": np.zeros(len(thermal.points))}, method=method)
    np.testing.assert_allclose(state.fields["t"], (2 + thermal.points[:, 0]) / 0.9, rtol=1e-6)
    np.testing.assert_allclose(state.fields["u"], 1 + 1j * (2 + optical.points[:, 0]) / 9, rtol=1e-6)


def test_bragg_gap():
    """Compare two Bloch frequencies with the dielectric bilayer transfer trace."""
    period = 600e-9
    errors = []
    for nodes in (9, 17, 33):
        mesh = fem.rectangle_mesh(size=(period, period / 5), shape=(nodes, 4))
        x = mesh.points[mesh.cells, 0].mean(axis=1)
        crystal = fem.PlanarMaxwell(mesh=mesh, permittivity=np.where(x < period / 2, 1.45**2, 2.1**2))
        modes = crystal.solve(wavevector=[0.8 * np.pi / period, 0], count=2)
        phase = np.pi * period * modes.frequency.real / 299792458
        trace = np.cos(1.45 * phase) * np.cos(2.1 * phase) - 0.5 * (1.45 / 2.1 + 2.1 / 1.45) * np.sin(1.45 * phase) * np.sin(2.1 * phase)
        errors.append(np.max(abs(trace - np.cos(0.8 * np.pi))))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.005


def test_dispersive_sweep():
    """Check cell weighting and passivity against independent single-frequency solves."""
    mesh = fem.box_mesh(size=(0.2, 0.2, 1), shape=(3, 3, 13))
    film = abs(mesh.points[mesh.cells, 2].mean(axis=1) - 0.5) < 0.25
    waves = [1.0, 1.4, 1.7]
    observed = []

    def dielectric(wavelength):
        """Return relative permittivity including the two vacuum leads."""
        observed.append(wavelength)
        return np.where(film, 2 + 0.2j * wavelength, 1)

    results = fem.sweep_maxwell_3d(mesh=mesh, wavelengths=waves, permittivity=dielectric)
    assert observed == waves
    for wavelength, result in zip(waves, results):
        single = fem.solve_maxwell_3d(mesh=mesh, wavelength=wavelength, permittivity=np.where(film, 2 + 0.2j * wavelength, 1))
        np.testing.assert_allclose(result.s21, single.s21, atol=1e-10)
    with pytest.raises(ValueError, match="passive"):
        fem.sweep_maxwell_3d(mesh=mesh, wavelengths=waves, permittivity=lambda wave: 1 + 1j * (1 - wave))


def test_driven_port_interface():
    """Converge complex reflection at a dielectric step including reference plane phase."""
    beta = np.pi * 1e6 * np.sqrt(4 * np.array([1.5, 1.8]) ** 2 - 1 / 0.4**2)
    reflection = (beta[0] - beta[1]) / beta.sum() * np.exp(0.5e-6j * beta[0])
    errors = []
    for n in (9, 17, 25, 45):
        mesh = fem.rectangle_mesh(size=(0.5e-6, 0.4e-6), shape=(n, n))
        epsilon = np.where(mesh.points[mesh.cells, 0].mean(1) < 0.25e-6, 1.5**2, 1.8**2)
        ports = fem.PlanarMaxwell(mesh=mesh, permittivity=epsilon).ports(wavelength=1e-6)
        assert ports.left_count == 1
        errors.append(abs(ports.scattering[0, 0] - reflection))
        np.testing.assert_allclose(ports.scattering.T, ports.scattering, atol=1e-11)
        np.testing.assert_allclose(ports.scattering.conj().T @ ports.scattering, np.eye(2), atol=1e-11)
    assert errors[0] > errors[1] > errors[2] > errors[3]
    assert errors[-1] < 0.004
    np.testing.assert_allclose(ports.beta, beta, rtol=0.003)
    with pytest.raises(ValueError, match="lossless"):
        fem.PlanarMaxwell(mesh=mesh, permittivity=2 + 0.1j).ports(wavelength=1e-6)
    with pytest.raises(ValueError, match="propagating"):
        fem.PlanarMaxwell(mesh=mesh).ports(wavelength=2e-6)


def test_large_feedback():
    """Recover a slowly contracting feedback equilibrium beyond the dense limit."""
    forcing = np.linspace(1, 2, 1024)
    system = fem.CoupledSystem(responses={"u": lambda fields, *_: forcing + 0.99 * fields["u"]})
    state = system.solve(initial={"u": np.zeros_like(forcing)}, method="anderson", iterations=6, rtol=1e-10)
    np.testing.assert_allclose(state.fields["u"], 100 * forcing, rtol=1e-9)
