"""Independent optical checks on vector ports, derivatives and circuit fits."""

import numpy as np
import pytest
import OptiFEM as fem


def test_vector_adjoint():
    mesh = fem.box_mesh(size=(0.75, 0.4, 0.6), shape=(3, 3, 6))
    centers = mesh.points[mesh.cells].mean(1)
    ids = np.flatnonzero((centers[:, 2] > 0.21) & (centers[:, 2] < 0.39))
    eps = np.ones(len(centers))
    eps[ids] = 1.7
    model = fem.MaxwellVolume(mesh=mesh, permittivity=eps, port_axis=2)
    amplitude, partials = model.port_derivative(wavelength=1.0, incident=0, outgoing=1, cells=ids)
    values = []
    for delta in (-1e-5, 1e-5):
        mod = eps.copy()
        mod[ids] += delta
        values.append(fem.MaxwellVolume(mesh=mesh, permittivity=mod, port_axis=2).ports(wavelength=1.0).scattering[1, 0])
    np.testing.assert_allclose(partials.sum(), (values[1] - values[0]) / 2e-5, rtol=1e-6)
    np.testing.assert_allclose(amplitude, np.mean(values), atol=1e-8)
    with pytest.raises(ValueError, match="fixed layer"):
        model.port_derivative(wavelength=1.0, incident=0, outgoing=1, cells=np.arange(len(eps)))


def test_loaded_guide():
    for n in (3, 4, 5):
        mesh = fem.box_mesh(size=(0.75, 0.4, 0.6), shape=(n, n, 2 * n))
        centers = mesh.points[mesh.cells].mean(1)
        eps = np.where(centers[:, 0] < 0.35, 1.15, 1.0)
        ports = fem.MaxwellVolume(mesh=mesh, permittivity=eps, port_axis=2).ports(wavelength=1)
        S = ports.scattering
        np.testing.assert_allclose(S.T, S, atol=1e-9)
        np.testing.assert_allclose(S.conj().T @ S, np.eye(2), atol=1e-9)
        assert np.min(ports.beta) > 4.65
        uniform = fem.MaxwellVolume(mesh=mesh, permittivity=1 + (eps - 1) * 1e-7, port_axis=2).ports(wavelength=1)
        np.testing.assert_allclose(uniform.beta, np.sqrt((2 * np.pi) ** 2 - (np.pi / 0.75) ** 2), rtol=0.003)


def test_two_pole_circuit():
    # Two independent passive through resonances with known loaded linewidths.
    poles = np.array([191 - 0.04j, 193 - 0.06j]) * 1e12
    frequency = np.linspace(190, 194, 81) * 1e12
    channels = 1 + 1j * poles.imag / (frequency[:, None] - poles)
    samples = channels[:, :, None] * np.eye(2)
    circuit = fem.fit_circuit(frequency=frequency[::2], scattering=samples[::2], count=2)
    np.testing.assert_allclose(circuit.poles, poles, rtol=1e-10)
    np.testing.assert_allclose(circuit.quality, [191 / 0.08, 193 / 0.12], rtol=1e-9)
    np.testing.assert_allclose(circuit.evaluate(frequency=frequency[1::2]), samples[1::2], atol=1e-10)
    with pytest.raises(ValueError):
        fem.fit_circuit(frequency=frequency, scattering=samples.conj(), count=2)
    with pytest.raises(ValueError, match="independent"):
        fem.fit_circuit(frequency=frequency, scattering=samples[:, :1, :1], count=2)


def test_polarization_conversion():
    basis = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    block = fem.polarization_block(scattering=np.diag([1, -1]), incident=[0, 1], outgoing=[0, 1], input_basis=basis, output_basis=basis)
    np.testing.assert_allclose(block, [[0, 1], [1, 0]], atol=1e-12)


def test_device_workflow():
    mesh = fem.box_mesh(size=(0.75, 0.4, 0.6), shape=(3, 3, 6))
    z = mesh.points[mesh.cells, 2].mean(1)
    film = (z > 0.2) & (z < 0.4)
    band = np.linspace(0.96, 1.04, 5)
    result = fem.optimize_volume_port(mesh=mesh, wavelengths=band[::2], background=1.0, regions=np.where(film, 0, -1), initial=[1.6], bounds=[[1.0, 2.0]], incident=0, outgoing=1, offsets=[[-0.02], [0.02]], iterations=3)
    assert result.objectives[-1] < result.objectives[0] and len(result.cases) == 3
    samples = fem.port_sweep(mesh=mesh, wavelengths=band, permittivity=lambda wl: np.where(film, result.parameters[0] + 0.1 * (wl - 1), 1.0))
    cascade = fem.connect_ports(scattering=[samples, samples], links=[(1, 2)])
    np.testing.assert_allclose(np.sum(abs(cascade) ** 2, axis=1), 1, atol=1e-9)
    assert np.max(abs(np.diff(samples[:, 1, 0]))) < 0.3


def test_stepped_cross_section():
    """Connect two dielectric patterns in a guide with an L-shaped cross-section."""
    box = fem.box_mesh(size=(0.8, 0.45, 0.8), shape=(6, 4, 6))
    x, y, _ = box.points[box.cells].mean(1).T
    nodes, cells = np.unique(box.cells[(x < 0.6) | (y < 0.3)], return_inverse=True)
    mesh = fem.FunctionSpace(points=box.points[nodes], cells=cells.reshape(-1, 4))
    x, y, z = mesh.points[mesh.cells].mean(1).T
    eps = np.where(z < 0.4, 1 + 0.2 * (x < 0.4), 1 + 0.3 * (y < 0.225))
    matrices = fem.port_sweep(mesh=mesh, wavelengths=[0.99, 1.0, 1.01], permittivity=lambda wl: eps)
    for response in matrices:
        np.testing.assert_allclose(response, response.T, atol=1e-9)
        np.testing.assert_allclose(response.conj().T @ response, np.eye(len(response)), atol=1e-9)


def test_tracked_propagation_constants():
    """Compare TE10 propagation against the empty rectangular guide dispersion."""
    mesh = fem.box_mesh(size=(0.75, 0.4, 0.6), shape=(8, 4, 5))
    wavelengths = np.linspace(0.98, 1.02, 5)
    matrices, beta = fem.port_sweep(mesh=mesh, wavelengths=wavelengths, permittivity=lambda wavelength: 1, return_beta=True)
    expected = np.sqrt((2 * np.pi / wavelengths) ** 2 - (np.pi / 0.75) ** 2)
    assert matrices.shape == (5, 2, 2)
    np.testing.assert_allclose(beta[:, 0], expected, rtol=0.01)
    np.testing.assert_allclose(beta[:, 1], expected, rtol=0.01)
