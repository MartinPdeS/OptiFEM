"""Independent references for 3D Maxwell edge solver."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("slab", [False, True])
def test_maxwell_ports(slab):
    """Compare complex amplitudes with the two-interface Fabry–Pérot solution."""
    index = 1.5 if slab else 1.0
    rho = (1 - index) / (1 + index)
    phase = np.exp(2j * np.pi * index / 4)
    reference = np.exp(2j * np.pi * 0.75) * np.array([rho * (1 - phase**2), (1 - rho**2) * phase]) / (1 - rho**2 * phase**2)
    errors = []
    for n in (2, 4, 6):
        mesh = fem.box_mesh(size=[3e-7, 2.5e-7, 1e-6], shape=(n + 1, n + 1, 4 * n + 1))
        z = mesh.points[mesh.cells, 2].mean(axis=1) * 1e6
        eps = np.where((z > 0.375) & (z < 0.625), index**2, 1.0)
        wave = fem.solve_maxwell_3d(mesh=mesh, wavelength=1e-6, permittivity=eps)
        errors.append(np.max(np.abs([wave.s11, wave.s21] - reference)))
        assert wave.residual < 1e-9
        assert abs(abs(wave.s11) ** 2 + abs(wave.s21) ** 2 - 1) < 0.003
    assert errors[2] < 0.013
    assert errors[2] < errors[1] < errors[0]
    if not slab:
        assert np.mean(np.cross(wave.electric, wave.magnetic.conj()).real[:, 2]) == pytest.approx(1 / 376.73, rel=0.01)


def test_absorbing_layer():
    """Check empty-guide PML reflection, plane selection and passive loss."""
    mesh = fem.box_mesh(size=[0.3, 0.25, 1.5], shape=(5, 5, 25))
    result = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, pml_depth=0.5)
    assert abs(result.s11) < 0.01
    assert abs(result.s21 - 1) < 0.02
    with pytest.raises(ValueError, match="Align"):
        fem.solve_maxwell_3d(mesh=mesh, wavelength=1, pml_depth=0.51)
    with pytest.raises(ValueError, match="passive"):
        fem.solve_maxwell_3d(mesh=mesh, wavelength=1, permittivity=1 - 0.01j)


def test_loss_and_edge_orientation():
    """Relabel vertices in an off-center lossy sample without changing its fields."""
    mesh = fem.box_mesh(size=[0.35, 0.22, 1], shape=(5, 4, 17))
    x, y, z = mesh.points[mesh.cells].mean(axis=1).T
    eps = np.where((x < 0.24) & (y < 0.15) & (z > 0.38) & (z < 0.71), 2.25 + 0.2j, 1)
    first = fem.solve_maxwell_3d(mesh=mesh, wavelength=1, permittivity=eps)
    permuted = fem.FunctionSpace(points=mesh.points[::-1].copy(), cells=len(mesh.points) - 1 - mesh.cells)
    second = fem.solve_maxwell_3d(mesh=permuted, wavelength=1, permittivity=eps)
    np.testing.assert_allclose(first.electric, second.electric, atol=1e-10)
    np.testing.assert_allclose(first.magnetic, second.magnetic, atol=1e-12)
    assert abs(first.s11) ** 2 + abs(first.s21) ** 2 < 0.99


def test_bidirectional_network():
    """Compare both launch directions with propagation in a matched empty guide."""
    errors = []
    for divisions in (2, 4):
        mesh = fem.box_mesh(size=[0.3, 0.25, 1], shape=(divisions + 1, divisions + 1, 4 * divisions + 1))
        network = fem.solve_tem_network(mesh=mesh, wavelength=1)
        errors.append(np.max(abs(network.scattering - np.array([[0, 1], [1, 0]]))))
        assert fem.verify_network(scattering=network.scattering, lossless=True, tolerance=0.005)["passed"]
        outgoing, electric, magnetic = network.excite(amplitudes=[1, 1j])
        assert np.allclose(outgoing, network.scattering @ [1, 1j])
        assert np.allclose(electric, network.forward.electric + 1j * network.reverse.electric)
        assert abs(np.cross(electric, magnetic.conj()).real[:, 2].mean()) < 2e-5
        with pytest.raises(ValueError):
            network.excite(amplitudes=[1, np.nan])
    assert errors[1] < errors[0] and errors[1] < 0.02


def test_coherent_power_screen():
    """Detect gain hidden from individual unit-input power checks."""
    assert not fem.verify_network(scattering=[[0.6, 0.6], [0.6, 0.6]])["passed"]
    assert not fem.verify_network(scattering=[[0, 0.5], [0.3, 0]])["passed"]
    assert fem.verify_network(scattering=[[0, 0.5], [0.5, 0]])["passed"]
    assert not fem.verify_network(scattering=[[0, 0.5], [0.5, 0]], lossless=True)["passed"]
    with pytest.raises(ValueError):
        fem.verify_network(scattering=[[np.nan]])


def test_extrapolation():
    """Recover a quadratic limit and withhold misleading estimates."""
    steps = np.array([1.0, 0.5, 0.25, 0.125])
    estimate = fem.refinement_estimate(spacings=steps, values=3 - steps**2)
    assert estimate["limit"] == pytest.approx(3)
    assert estimate["correction"] == pytest.approx(steps[-1] ** 2)
    assert np.allclose(estimate["orders"], 2)
    for values in ([1, 2, 1, 2], [1, 1, 1, 1], [1, 2, 4, 8], [0, 8, 12, 12.01]):
        assert fem.refinement_estimate(spacings=steps, values=values)["limit"] is None
    with pytest.raises(ValueError):
        fem.refinement_estimate(spacings=[1, 0.5, 0.3, 0.1], values=steps)
