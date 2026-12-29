"""Independent controls for narrowband transients, cylindrical leakage and open ports."""

from math import pi, sqrt
import numpy as np
import pytest
import OptiFEM as fem


def test_complex_envelope():
    f = 193.4e12
    poles = f + np.array([-18 - 10j, 35 - 21j]) * 1e9
    residues = np.array([[[1, 2j], [2j, 1]], [[2j, -1], [-1, 0]]]) * 1e9
    direct = np.eye(2) * 0.4
    circuit = fem.CompactCircuit(poles, residues, direct, 0, (f - 2e12, f + 2e12))
    t = np.array([0, 2, 7, 10, 26, 34, 400, 420]) * 1e-12
    drive = np.tile([1, 0.3j], (len(t), 1))
    drive[-1] = 0
    out, end = circuit.transient(time=t, incident=drive, carrier=f)
    # Exact build-up, including the sign of the detuning and prompt feedthrough.
    gain = (1 - np.exp(2j * pi * (f - poles) * t[:-1, None])) / (f - poles)
    target = direct @ drive[0] + np.einsum("tp,pij,j->ti", gain, residues, drive[0])
    np.testing.assert_allclose(out[:-1], target, atol=1e-13)
    np.testing.assert_allclose(out[-2], circuit.evaluate(frequency=f) @ drive[0], atol=1e-10)
    _, state = circuit.transient(time=t[:4], incident=drive[:4], carrier=f)
    tail, final = circuit.transient(time=t[3:], incident=drive[3:], carrier=f, initial=state)
    np.testing.assert_allclose(tail, out[3:])
    np.testing.assert_allclose(final, end)
    with pytest.raises(ValueError):
        circuit.transient(time=t[::-1], incident=drive, carrier=f)


def test_cyclic_dual():
    space = fem.sector_mesh(core_radius=4.1e-6, outer_radius=32.8e-6, resolution=4, sectors=6)
    r = np.linalg.norm(space.points[space.cells[:, :3]].mean(axis=1), axis=1)
    rotation = fem.Rotation(sectors=6, harmonic=1)
    options = dict(space=space, wavelength=1.55e-6, refractive_index=np.where(r < 4.1e-6, 1.451 + 1e-6j, 1.444), order=2, target_index=1.4475, rotation=rotation)
    right = fem.solve_vector_modes(**options)
    left = fem.solve_backward_modes(**options)
    dual = fem.solve_adjoint_modes(**options)
    assert left._boundaries[2].phase == pytest.approx(rotation.phase.conjugate())
    assert dual._boundaries[2] == rotation
    np.testing.assert_allclose(-left.effective_indices, right.effective_indices, rtol=1e-8)
    np.testing.assert_allclose(dual.effective_indices.imag, -right.effective_indices.imag, rtol=1e-4, atol=0)
    np.testing.assert_allclose(left.physical_power, -dual.physical_power, rtol=1e-6, atol=0)
    np.testing.assert_allclose(right.decompose_lossy(other=right, backward=left).coefficients, [[1]], atol=1e-10)


def test_hollow_core():
    pytest.importorskip("scipy")
    wave = 1.55e-6
    radius = 6e-6
    target = sqrt(1 - (3.831706 * wave / (2 * pi * radius)) ** 2)
    fiber = dict(radius=radius, wavelength=wave, layers=[(wave / (4 * sqrt(n * n - target**2)), n) for n in [1.45, 1.05] * 11], exterior=1.45, target_index=target)
    runs = [fem.hollow_core_mode(**fiber, resolution=n) for n in (4, 8, 16)]
    # Outgoing Hankel transfer at 40 decimal digits, in dB/km.
    errors = np.abs([run["loss_db_per_km"] - 0.001268189259677723 for run in runs])
    assert errors[2] < errors[1] < errors[0] and errors[2] < 2e-10
    pytest.importorskip("mpmath")
    refs = [fem.hollow_core_reference(**fiber, digits=d) for d in (26, 36)]
    pml = [fem.hollow_core_mode(**fiber, resolution=16, **change)["index"] for change in (dict(pml_waves=4), dict(strength=4))]
    options = dict(reference=refs[0], refined_reference=refs[1], mesh_indices=[v["index"] for v in runs], pml_indices=pml, wavelength=wave, relative_tolerance=1e-5)
    assert fem.qualify_hollow_core(**options)["passed"]
    pml[0] = pml[0].conjugate()
    assert not fem.qualify_hollow_core(**options)["passed"]


def test_open_ports():
    pytest.importorskip("shapely", minversion="2.1")
    pytest.importorskip("scipy")
    errors = []
    for n in (8, 12, 16):
        box = fem.box_mesh(size=(2e-6, 1.6e-6, 0.3e-6), shape=(n + 1, n + 1, n // 4 + 1))
        corner = (box.points[:, 0] > 1.51e-6) & (box.points[:, 1] > 1.21e-6)
        used, local = np.unique(box.cells[~corner[box.cells].any(axis=1)].ravel(), return_inverse=True)
        mesh = fem.FunctionSpace(points=box.points[used], cells=local.reshape(-1, 4))
        x, y, _ = mesh.points[mesh.cells].mean(axis=1).T
        core = (abs(x - 1e-6) < 0.5e-6) & (abs(y - 0.8e-6) < 0.4e-6)
        device = fem.MaxwellVolume(mesh=mesh, permittivity=np.where(core, (2 + 0.008j) ** 2, 1.0), radiation=True)
        planes = mesh.points[mesh.boundary_facets, 2]
        ports = [dict(faces=np.flatnonzero((planes == end).all(axis=1)), target_index=1.8) for end in (planes.min(), planes.max())]
        options = dict(wavelength=1.55e-6, apertures=ports, padding=0.4e-6, pml_thickness=0.9e-6, spacing=0.15e-6)
        net = device.open_ports(**options)
        assert np.all(net.beta.imag > 0) and max(net.residuals) < 1e-8
        out, voltages = net.excite(amplitudes=[1, 0])
        assert np.isfinite(device.electric(values=voltages)).all()
        errors.append(abs(abs(out[1]) ** 2 - np.exp(-2 * net.beta[0].imag * 0.3e-6)))
    assert errors[-1] < errors[1] < errors[0] and errors[-1] < 0.015
    with pytest.raises(ValueError, match="disjoint"):
        device.open_ports(**dict(options, apertures=ports * 2))
