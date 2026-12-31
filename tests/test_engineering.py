"""Analytical and convergence controls for coupled device studies."""

import numpy as np
import pytest
import OptiFEM as fem


def test_ring():
    """Compare annular conduction with the 1D column solution and critical coupling."""
    ring = fem.Microring()
    power = 2e-4
    exact = power * (ring.buried / 1.4 + ring.height / (3 * 130)) / (2 * np.pi * ring.radius * ring.width)
    errors = []
    for n in (16, 32, 64):
        result = ring.study(sectors=n, power=power, tolerance=0)
        section = result["section"]
        triangles = np.column_stack((section["r"], section["z"]))[section["triangles"]]
        areas = abs(np.linalg.det(triangles[:, 1:] - triangles[:, :1])) / 2
        assert np.all(areas > 0)
        assert areas.sum() == pytest.approx(ring.width * (ring.height + ring.buried), rel=1e-10, abs=0)
        errors.append(abs(result["rise"] / exact - 1))
        assert result["thermal_balance"] < power * 1e-8
        assert abs(ring.transfer(wavelengths=result["hot"], rise=result["rise"], gap=result["optimal_gap"])) < 1e-7
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 0.002
    wavelengths = np.linspace(result["hot"] - result["linewidth"], result["hot"] + result["linewidth"], 5001)
    curve = abs(ring.transfer(wavelengths=wavelengths, rise=result["rise"])) ** 2
    assert np.mean(curve < (1 + curve.min()) / 2) == pytest.approx(0.5, abs=0.001)
    robust = ring.study(sectors=16, power=0)
    assert robust["hot"] == robust["cold"]
    assert robust["worst_power"] < 0.005
    with pytest.raises(ValueError):
        ring.study(gap_bounds=(0, 5e-7))


def test_cad_ring():
    """Verify material volumes and shared host interfaces after OCC fragmentation."""
    pytest.importorskip("gmsh")
    ring = fem.Microring(radius=1e-6, gap=0.3e-6)
    with fem.CAD() as model:
        mesh = model.ring_mesh(ring=ring, spacing=0.32e-6, gap_intervals=2)
    volumes = {name: mesh.measures[mesh.cell_labels == i].sum() for i, name in enumerate(mesh.region_names)}
    assert volumes["ring"] == pytest.approx(2 * np.pi * ring.radius * ring.width * ring.height, rel=0.015, abs=0)
    assert volumes["bus"] == pytest.approx(3.35e-6 * ring.width * ring.height, rel=1e-8, abs=0)
    assert mesh.boundary_measures.sum() == pytest.approx(2 * (3.35 * 4.1 + (3.35 + 4.1) * 1.12) * 1e-12, rel=1e-6, abs=0)


def test_cad_operations(tmp_path):
    """Check a drilled extrusion, two copies and a STEP round trip."""
    pytest.importorskip("gmsh")
    path = tmp_path / "bracket.step"
    with fem.CAD(unit=1e-3) as cad:
        surface = cad.profile(points=[(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)])
        solid = cad.extrude(surface=surface, vector=(0, 0, 0.4))
        bore = cad.occ.addCylinder(1, 0.5, -0.1, 0, 0, 0.6, 0.2)
        drilled = cad.combine(first=solid, second=[bore], operation="difference")
        cad.pattern(solids=drilled, count=2, step=(0, 1.5, 0))
        cad.occ.synchronize()
        cad.gmsh.write(str(path))
    with fem.CAD(unit=1e-3) as cad:
        parts = cad.import_step(path=path)
        mesh = cad.mesh(regions={"bracket": parts}, spacing=0.2)
    assert mesh.measures.sum() == pytest.approx(2 * 0.4 * (2 - np.pi * 0.04) * 1e-9, rel=0.01, abs=0)


def test_periodic_volume():
    """Both transverse empty-lattice branches approach the light cone."""
    k = np.array([1.0, 1.3, -0.4])
    exact = 299792458 * np.linalg.norm(k) / (2 * np.pi)
    errors = []
    for n in (3, 4, 5):
        mesh = fem.box_mesh(size=(1, 0.8, 0.6), shape=(n,) * 3)
        model = fem.MaxwellVolume(mesh=mesh, wavevector=k)
        modes = model.modes(target=0.995 * exact, count=2)
        errors.append(max(abs(modes.frequency / exact - 1)))
        assert modes.residual.max() < 1e-7
        assert np.isinf(modes.quality).all()
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 0.003


def test_volume_loss_and_transient():
    """Uniform complex dielectric rescales a rectangular PEC cavity spectrum."""
    mesh = fem.box_mesh(size=(1, 0.8, 0.6), shape=(4,) * 3)
    frequency = 299792458 * np.hypot(1, 1 / 0.8) / 2
    model = fem.MaxwellVolume(mesh=mesh)
    base = model.modes(target=frequency, count=1)
    assert base.frequency[0].real == pytest.approx(frequency, rel=0.012)
    eps = 2 + 0.02j
    mode = fem.MaxwellVolume(mesh=mesh, permittivity=eps).modes(target=frequency / np.sqrt(eps), count=1)
    np.testing.assert_allclose(mode.frequency, base.frequency / np.sqrt(eps), rtol=1e-9)
    assert mode.quality[0] == pytest.approx(100.00249994, rel=1e-8)
    initial = base.integrals[:, 0].real
    period = 1 / base.frequency[0].real
    errors = []
    for count in (8, 16, 32):
        _, final, _ = list(model.transient(initial=initial, step=period / count, steps=count // 4))[-1]
        errors.append(np.linalg.norm(final) / np.linalg.norm(initial))
    assert errors[2] < errors[1] / 3 < errors[0] / 9


def test_volume_ports():
    """Check TE10 cutoff, complex propagation and port power on three grids."""
    errors = []
    beta = np.sqrt((2 * np.pi) ** 2 - (np.pi / 0.75) ** 2)
    for n in (4, 5, 6):
        mesh = fem.box_mesh(size=(0.75, 0.4, 0.5), shape=(n, n, 2 * n))
        device = fem.MaxwellVolume(mesh=mesh, port_axis=2)
        ports = device.ports(wavelength=1)
        assert ports.left_count == 1 and len(ports.beta) == 2
        np.testing.assert_allclose(ports.scattering.conj().T @ ports.scattering, np.eye(2), atol=1e-9)
        np.testing.assert_allclose(ports.beta, beta, rtol=0.001)
        errors.append(abs(ports.scattering[0, 0]))
        assert abs(abs(ports.scattering[1, 0].real) - abs(np.cos(beta * 0.5))) < 0.03
    assert errors[2] < errors[1] < errors[0]
    assert errors[-1] < 0.002


def test_sources():
    """A centroid dipole equals a volume-normalized current, and SHG is quadratic."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
    points = mesh.points[mesh.cells].mean(1)
    jacobian = fem.radial_stretch(points=points, centre=[0.5] * 3, radius=0.35, depth=0.15, strength=0.5)
    np.testing.assert_allclose(jacobian[np.linalg.norm(points - 0.5, axis=1).argmin()], np.eye(3))
    model = fem.MaxwellVolume(mesh=mesh, jacobian=jacobian)
    cell = np.linalg.norm(points - 0.5, axis=1).argmin()
    moment = np.array([0, 2e-14, 0])
    dipole = model.dipole(wavelength=1.1, position=points[cell], moment=moment)
    current = np.zeros_like(points, dtype=complex)
    current[cell] = -2j * np.pi * 299792458 / 1.1 * moment / mesh.measures[cell]
    np.testing.assert_allclose(model.drive(wavelength=1.1, current=current), dipole, atol=1e-12)
    source = fem.gaussian_sheet(mesh=mesh, centre=[0.5] * 3, normal=[0, 0, 1], polarization=[0, 1, 0], waist=0.3, thickness=0.25, amplitude=1)
    pump = model.electric(values=model.drive(wavelength=1.2, current=source))
    chi = np.zeros((3, 3, 3))
    chi[0, 1, 1] = 1e-10
    second = model.second_harmonic(pump=pump, wavelength=1.2, susceptibility=chi)
    assert np.linalg.norm(second) > 0
    np.testing.assert_allclose(model.second_harmonic(pump=2 * pump, wavelength=1.2, susceptibility=chi), 4 * second)
    np.testing.assert_allclose(model.apply(values=dipole, wavelength=1.1), model.apply(values=model.drive(wavelength=1.1, current=current), wavelength=1.1), atol=1e-11)


def test_adjoint():
    """Directional finite differences check the filtered reciprocal sensitivity."""
    mesh = fem.rectangle_mesh(size=(2, 1.2), shape=(15, 10))
    x, y = mesh.points[mesh.cells].mean(1).T
    design = (abs(x - 1) < 0.45) & (y > 0.45)
    model = fem.PortOptimizer(mesh=mesh, design=design, background=1, material=2, wavelengths=[1, 1.02], targets={2: 0.5, 3: 0.5}, radius=0.18, variations=[-0.02, 0.02])
    seed = np.full(design.sum(), 0.37)
    direction = np.random.default_rng(42).standard_normal(len(seed))
    _, gradient, _ = model.evaluate(variables=seed)
    up, down = [model.evaluate(variables=seed + h * direction)[0] for h in (1e-5, -1e-5)]
    assert gradient @ direction == pytest.approx((up - down) / 2e-5, rel=1e-6)
    states = []
    result = model.optimize(initial=seed, iterations=4, checkpoint=states.append)
    assert result.history[-1] < 0.1 * result.history[0]
    assert len(states) == len(result.history)
    resumed = model.optimize(initial=states[1].variables, iterations=3)
    np.testing.assert_allclose(resumed.variables, result.variables)


def test_enthalpy():
    """A spatially uniform heating step crosses a smooth latent-heat transition."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(5, 5))
    heat = fem.EnthalpyHeat(mesh=mesh, conductivity=1, capacity=2, slope=0.001, reference=290, melting=300, latent=100, width=3)
    power = heat.enthalpy(temperature=310) - heat.enthalpy(temperature=290)
    result = heat.solve(initial=290, step=1, source=power)
    np.testing.assert_allclose(result.values, 310, atol=1e-6)
    radiation = fem.EnthalpyHeat(mesh=mesh, conductivity=1, capacity=2, reference=300, emissivity=0.8)
    steady = radiation.solve(initial=300, source=50)
    assert radiation.radiation @ (steady.values**4 - 300**4) == pytest.approx(50, rel=1e-7)


def test_contact():
    """Two disconnected unit squares with unit interfacial resistance in series."""
    box = fem.rectangle_mesh(size=(1, 1), shape=(4, 4))
    n = len(box.points)
    mesh = fem.FunctionSpace(points=np.vstack((box.points, box.points + [1, 0])), cells=np.vstack((box.cells, box.cells + n)))
    x, y = box.points.T
    links = [(a, b + n, 1 / 8 if y[a] in (0, 1) else 1 / 4) for a, b in zip(np.flatnonzero(x == 1), np.flatnonzero(x == 0))]
    heat = fem.EnthalpyHeat(mesh=mesh, conductivity=1, capacity=1, links=links)
    fixed = np.flatnonzero(np.isin(mesh.points[:, 0], [0, 2]))
    state = heat.solve(initial=301, fixed=fixed, temperature=np.where(mesh.points[fixed, 0] == 0, 303, 300))
    np.testing.assert_allclose(state.values, np.r_[303 - x, 301 - x], atol=1e-8)


def test_fluid():
    """Couette velocity and transverse thermal advection preserve linear profiles."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(9, 9))
    nodes = np.unique(mesh.boundary_facets)
    expected = np.zeros_like(mesh.points)
    expected[:, 0] = mesh.points[:, 1]
    flow = fem.laminar_flow(mesh=mesh, viscosity=1, density=1, boundary_velocity=expected[nodes])
    np.testing.assert_allclose(flow.velocity, expected, atol=1e-9)
    heat = fem.EnthalpyHeat(mesh=mesh, conductivity=1, capacity=1)
    temperature = heat.solve(initial=300, fixed=nodes, temperature=300 + mesh.points[nodes, 1], velocity=flow.velocity[mesh.cells].mean(1))
    np.testing.assert_allclose(temperature.values, 300 + mesh.points[:, 1], atol=1e-8)


def test_solid():
    """Uniaxial neo-Hookean force, rigid stop, harmonic limit and prestress scaling."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(4, 3, 3))
    solid = fem.ElasticSolid(space=mesh, young=1e6, poisson=0, clamp="x_min")
    mask = np.zeros(len(mesh.boundary_facets))
    mask[mesh.face_indices(name="x_max")] = 1
    load = mesh.integral_weights(boundary=True, coefficient=mask)[:, None] * np.array([1e5, 0, 0])
    free = solid.finite_strain(forces=load)
    np.testing.assert_allclose(free.displacement[:, 0], mesh.points[:, 0] * (0.1 + np.sqrt(1.01) - 1), atol=1e-10)
    contact = solid.finite_strain(forces=load, wall=([1, 0, 0], 1.05, 1e8))
    assert 0.05 < contact.displacement[:, 0].max() < 0.051
    harmonic = solid.harmonic(forces=load, frequency=0, density=1)
    np.testing.assert_allclose(harmonic[:, 0], 0.1 * mesh.points[:, 0], atol=1e-10)
    first, _ = solid.buckling(stress=-free.stress)
    second, _ = solid.buckling(stress=-2 * free.stress)
    np.testing.assert_allclose(first, 2 * second)


def test_schwarz():
    """Overlapping blocks recover a manufactured solution and reuse their factors."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(20, 21))
    matrix = mesh.stiffness() + mesh.mass()
    x, y = mesh.points.T
    solver = fem.SchwarzSolver(matrix=matrix, partitions=np.minimum((x * 4).astype(int), 3))
    for exact in (np.sin(x * 5) + y, x * y):
        load = matrix @ exact
        values, history = solver.solve(rhs=load)
        assert history[-1] < 1e-9 and len(history) < 60
        np.testing.assert_allclose(values, exact, atol=1e-8)
        assert len(solver.solve(rhs=load, initial=values)[1]) == 1


def test_envelope():
    """Check delayed phase, integrated gain and the fundamental soliton."""
    time = np.arange(-256, 256) * 0.05
    pulse = 1 / np.cosh(time)
    phase = 0.8 * pulse**2 + 0.2 * np.roll(pulse**2, 1)
    output = fem.propagate_envelope(pulse=pulse, interval=0.05, length=1, steps=4, dispersion=0, nonlinearity=1, delayed=0.2, response=[0, 1])
    np.testing.assert_allclose(output, pulse * np.exp(1j * phase), atol=1e-12)
    amplified = fem.propagate_envelope(pulse=pulse, interval=0.05, length=1, steps=10, dispersion=-1, nonlinearity=1, gain=0.2)
    assert np.linalg.norm(amplified) / np.linalg.norm(pulse) == pytest.approx(np.exp(0.1))
    errors = []
    for steps in (8, 16, 32):
        field = fem.propagate_envelope(pulse=pulse, interval=0.05, length=1, steps=steps, dispersion=-1, nonlinearity=1)
        errors.append(np.linalg.norm(field - pulse * np.exp(0.5j)) / np.linalg.norm(pulse))
    assert errors[2] < errors[1] / 3 < errors[0] / 9


def test_quadratic_cad_interface():
    """Recover spherical inclusion volume and an affine field on both sides."""
    pytest.importorskip("gmsh")
    errors = []
    for h in (0.55, 0.4, 0.3):
        with fem.CAD(unit=1) as cad:
            host = cad.occ.addBox(-1, -1, -1, 2, 2, 2)
            inclusion = cad.occ.addSphere(0.12, 0, 0, 0.55)
            mesh = cad.mesh(regions={"matrix": [host], "bead": [inclusion]}, spacing=h, curvature=8, order=2)
        assert mesh.order == 2
        inside = mesh.cell_labels == list(mesh.region_names).index("bead")
        errors.append(abs(mesh.measures[inside].sum() / (4 * np.pi * 0.55**3 / 3) - 1))
        assert mesh.measures.sum() == pytest.approx(8, rel=1e-10)
        boundary = np.unique(mesh.boundary_facets)
        assert np.allclose(np.max(abs(mesh.points[boundary]), axis=1), 1)
    assert errors[-1] < errors[0] and errors[-1] < 0.003
    for solver in (fem.ThermalSolver(mesh=mesh, conductivity=2), fem.CurrentSolver(mesh=mesh, conductivity=3), fem.ElectrostaticSolver(mesh=mesh, permittivity=4)):
        expected = 2 + mesh.points @ np.array([0.1, 0.2, -0.4])
        solver.set_fixed_nodes(nodes=boundary, value=expected[boundary])
        np.testing.assert_allclose(solver.solve().values, expected, atol=2e-8, rtol=0)


def test_cad_assembly_exchange(tmp_path):
    """Touching faces have zero overlap and STEP preserves physical dimensions."""
    pytest.importorskip("gmsh")
    with fem.CAD() as cad:
        boxes = [cad.occ.addBox(x, 0, 0, 2, 1, 1) for x in (0, 1.5, 3.5)]
        collisions = cad.interferences(groups=[[tag] for tag in boxes])
        assert len(collisions) == 1 and collisions[0][:2] == (0, 1)
        assert collisions[0][2] == pytest.approx(0.5)
        cad.export_step(path=tmp_path / "parts.step")
        assert cad.occ.getMass(3, boxes[0]) == pytest.approx(2)
    with fem.CAD(unit=1e-3) as cad:
        parts = cad.import_step(path=tmp_path / "parts.step")
        assert len(parts) == 3
        assert sum(cad.occ.getMass(3, tag) for tag in parts) == pytest.approx(6e-9, rel=1e-5, abs=0)


def test_coherent_ports():
    """Reference shifts preserve power and coherent excitation is linear."""
    mesh = fem.rectangle_mesh(size=(2, 1.2), shape=(20, 12))
    ports = fem.PlanarMaxwell(mesh=mesh, permittivity=1).ports(wavelength=1)
    amplitudes = np.array([0.6, 0.8j, 0, 0])
    output, field = ports.excite(amplitudes=amplitudes)
    assert np.linalg.norm(output) == pytest.approx(1)
    np.testing.assert_allclose(field, 0.6 * ports.fields[:, 0] + 0.8j * ports.fields[:, 1], atol=1e-13)
    shifted = ports.reference_planes(left=0.1, right=-0.2)
    np.testing.assert_allclose(abs(shifted), abs(ports.scattering), atol=1e-14)
    assert shifted[2, 0] == pytest.approx(ports.scattering[2, 0] * np.exp(-0.1j * ports.beta[0]))
    with pytest.raises(ValueError):
        ports.excite(amplitudes=[1])


@pytest.mark.parametrize("aggregation", ["worst", "rms"])
def test_robust_fill(aggregation):
    """Check the active worst-case derivative and projected physical volume."""
    mesh = fem.rectangle_mesh(size=(2, 1.2), shape=(12, 8))
    x, y = mesh.points[mesh.cells].mean(1).T
    design = (x > 0.6) & (x < 1.3) & (y > 0.32)
    optimizer = fem.PortOptimizer(mesh=mesh, design=design, background=1, material=2, wavelengths=[1], targets={2: 0.6, 3: 0.4}, radius=0.25, variations=[-0.1, 0.1], aggregation=aggregation)
    initial = np.full(design.sum(), 0.45)
    loss, gradient, powers = optimizer.evaluate(variables=initial)
    losses = np.mean((powers - [0.6, 0.4]) ** 2, axis=1)
    assert loss == pytest.approx(np.max(losses) if aggregation == "worst" else np.sqrt(np.mean(losses**2)))
    direction = np.random.default_rng(42).normal(size=len(initial))
    difference = (optimizer.evaluate(variables=initial + 1e-6 * direction)[0] - optimizer.evaluate(variables=initial - 1e-6 * direction)[0]) / 2e-6
    assert gradient @ direction == pytest.approx(difference, rel=1e-5, abs=1e-8)
    steps = []
    result = optimizer.optimize(initial=initial, max_fill=0.27, iterations=3, checkpoint=steps.append)
    assert len(steps) > 1
    for step in steps:
        assert np.average(step.density, weights=mesh.measures[design]) <= 0.27 + 1e-12
    resumed = optimizer.optimize(initial=steps[1].variables, max_fill=0.27, iterations=2)
    np.testing.assert_allclose(result.variables, resumed.variables, atol=1e-10)


def test_replayed_plate():
    """A drilled plate retains its named support when the sketch changes."""
    pytest.importorskip("gmsh")
    history = [dict(name="plate", op="extrude", points=[[0, 0, 0], ["$width", 0, 0], ["$width", 1, 0], [0, 1, 0]], vector=[0, 0, "$height"]), dict(name="bore", op="cylinder", origin=[1, 0.5, -0.1], vector=[0, 0, 2], radius=0.2), dict(name="part", op="difference", inputs=["plate", "bore"])]
    for width, height in [(2, 0.4), (3, 0.8)]:
        with fem.CAD() as cad:
            solids, faces = cad.replay(features=history, parameters=dict(width=width, height=height), faces={"sink": ("part", "+z")})
            assert set(solids) == {"part"}
            assert cad.occ.getMass(3, solids["part"][0]) == pytest.approx(height * (width - np.pi * 0.04))
            assert cad.occ.getCenterOfMass(2, faces["sink"])[2] == pytest.approx(height)
    with fem.CAD() as cad, pytest.raises(ValueError, match="consumed"):
        cad.replay(features=history + [dict(op="mirror", name="copy", inputs=["plate"], normal=[1, 0, 0])], parameters=dict(width=2, height=0.5))


def test_multimode_launch():
    """Recover modal power and forward Poynting flux for coherent TE inputs."""
    mesh = fem.box_mesh(size=(1.2, 0.4, 0.6), shape=(9, 4, 7))
    device = fem.MaxwellVolume(mesh=mesh, port_axis=2)
    network = device.ports(wavelength=1)
    assert network.left_count == 2 and max(network.residuals) < 1e-10
    assert fem.verify_network(scattering=network.scattering, lossless=True, tolerance=1e-8)["passed"]
    outgoing, values = network.excite(amplitudes=[1, 1j, 0, 0])
    assert np.linalg.norm(outgoing) ** 2 == pytest.approx(2)
    electric = device.electric(values=values)
    magnetic = device.magnetic(values=values, wavelength=1)
    density = np.cross(electric, magnetic.conj()).real[:, 2] / 2
    assert density @ mesh.measures / 0.6 == pytest.approx(2, rel=0.1)


def test_periodic_ring_winding():
    ring = fem.Microring()
    for sectors in (8, 17, 64):
        mesh = ring.thermal_mesh(sectors=sectors, radial=4, vertical=12)
        vertices = mesh.points[mesh.cells]
        det = np.linalg.det(vertices[:, 1:] - vertices[:, :1])
        assert np.all(det > 0)
        expected = sectors * np.sin(2 * np.pi / sectors) * ring.radius * ring.width * (ring.buried + ring.height)
        assert det.sum() / 6 == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("method", ["auto", "arc"])
def test_continuation_folds(method):
    """The cubic has a local maximum at load 0.552 and a minimum at 0.148."""
    from OptiFEM.mechanics import _equilibrium_path, SparseMatrix

    def evaluate(u, factor, tangent):
        x = u[0]
        matrix = SparseMatrix.from_coo(size=1, rows=[0], columns=[0], values=[3 * x**2 - 6 * x + 2.35]) if tangent else None
        return np.array([x * ((x - 1.5) ** 2 + 0.1) - factor]), matrix, None

    history = []
    displacement, residual, _ = _equilibrium_path(
        evaluate=evaluate,
        force=np.ones(1),
        fixed=[],
        steps=10,
        iterations=2,
        rtol=1e-9,
        continuation=method,
        history=history,
    )
    loads = np.array([row["load"] for row in history if row["accepted"]])
    assert loads[-1] == 1
    descending = np.flatnonzero(np.diff(loads) < 0)
    assert loads[descending[0]] == pytest.approx(0.552, abs=0.002)
    assert min(loads[descending + 1]) == pytest.approx(0.148, abs=0.002)
    assert displacement[0] == pytest.approx(2.11126831, abs=1e-8)
    assert abs(residual[0]) <= 1e-9
    if method == "auto":
        failed = next(i for i, row in enumerate(history) if not row["accepted"])
        assert history[failed + 1]["start"] == history[failed - 1]["load"]
        assert history[failed + 1]["method"] == "arc"
    assert any(len(row["damping"]) > 2 for row in history)


def test_solid_continuation():
    """Recover the analytical compression solution and balance the full applied force."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 2, 2))
    solid = fem.ElasticSolid(space=mesh, young=1e6, poisson=0, clamp="x_min")
    mask = np.zeros(len(mesh.boundary_facets))
    mask[mesh.face_indices(name="x_max")] = 1
    load = mesh.integral_weights(boundary=True, coefficient=mask)[:, None] * np.array([-2e5, 0, 0])
    for method in ("arc", "load", "auto"):
        history = []
        result = solid.finite_strain(forces=load, continuation=method, history=history)
        np.testing.assert_allclose(
            result.displacement[:, 0],
            mesh.points[:, 0] * (np.sqrt(1.04) - 1.2),
            atol=1e-9,
        )
        np.testing.assert_allclose(result.reactions.sum(axis=0), [2e5, 0, 0], atol=1e-6)
        assert history[-1]["load"] == 1 and history[-1]["residuals"][-1] <= solid.rtol
    with pytest.raises(ValueError, match="continuation"):
        solid.finite_strain(forces=load, continuation="unknown")


@pytest.mark.parametrize("solver", ["direct", "gmres"])
def test_quadratic_shear(solver):
    """For u_y = a x², J=1 and P_xy=P_yx=2 mu a x exactly."""
    mesh = fem.box_mesh(size=(1, 0.6, 0.3), shape=(7, 5, 4)).quadratic()
    solid = fem.ElasticSolid(space=mesh, young=1e6, poisson=0.25, clamp="x_min", method="nonlinear")
    x = mesh.points[:, 0] - mesh.points[:, 0].min()
    slope = 2 * 4e5 * 0.04
    force = np.zeros_like(mesh.points)
    force[:, 1] = -slope * mesh.integral_weights()
    for face, component, sign in [("x_max", 1, 1), ("y_max", 0, 1), ("y_min", 0, -1)]:
        mask = np.zeros(len(mesh.boundary_facets))
        mask[mesh.face_indices(name=face)] = sign
        force[:, component] += slope * (mesh.boundary_mass(coefficient=mask) @ x)
    history = []
    result = solid.finite_strain(forces=force, steps=3, continuation="arc", linear_solver=solver, history=history)
    np.testing.assert_allclose(result.displacement[:, 1], 0.04 * x**2, atol=1e-9)
    np.testing.assert_allclose(result.displacement[:, [0, 2]], 0, atol=1e-9)
    np.testing.assert_allclose(result.stress[:, 0, 1], slope * x[mesh.cells[:, :4]].mean(axis=1), atol=1e-4)
    if solver == "gmres":
        assert max(i for row in history for i in row.get("linearIterations", [])) > 1


def test_solid_stability_and_traction():
    """Compression destabilizes a slender column even at a converged equilibrium."""
    from OptiFEM.device_physics import loaded_solid

    mesh = fem.box_mesh(size=(0.01, 0.003, 0.002), shape=(5, 3, 3))
    history, indicators = [], {}
    result, *_, reaction = loaded_solid(mesh=mesh, young=1e6, poisson=0, face="x_max", clamp="x_min", traction=-1e5, steps=10, history=history, indicators=indicators, stability=True)
    assert history[0]["lowestStiffness"] > 0 > history[-1]["lowestStiffness"]
    assert history[-1]["residuals"][-1] <= 1e-9
    assert history[-1]["peakMeters"] == pytest.approx(abs(result.displacement[:, 0].min()))
    np.testing.assert_allclose(reaction, [0.6, 0, 0], atol=1e-9)
    np.testing.assert_array_equal(indicators["traction"], 0)
