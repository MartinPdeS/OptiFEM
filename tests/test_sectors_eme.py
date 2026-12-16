"""Numerical controls for rotational traces, mirrors and bidirectional EME."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.fixture
def fiber():
    """Return a fitted fiber with independent HE11 index 1.447483007."""
    return fem.geometries.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=np.hypot(1.444023621703261, 0.14), cladding=1.444023621703261, resolution=4)


def test_cyclic_he11(fiber):
    """Both helical classes should approach the same full-circle root."""
    settings = dict(wavelength=1.55e-6, target_index=1.4475, order=2)
    full = fiber.solve(**settings)
    for sectors in (4, 6, 8):
        for harmonic in (1, -1):
            sector = fiber.solve(rotation=fem.Rotation(sectors=sectors, harmonic=harmonic), **settings)
            np.testing.assert_allclose(sector.effective_indices, 1.447483007, atol=3e-7, rtol=0)
            np.testing.assert_allclose(sectors * sector.effective_area, full.effective_area, rtol=2e-4, atol=0)
            assert len(sector.space.cells) < len(full.space.cells) / 2
    invariant = fiber.solve(rotation=fem.Rotation(sectors=4, harmonic=0), **settings)
    assert invariant.effective_indices.real[0] < 1.445


def test_fiber_mirrors(fiber):
    """Compare fitted radial halves and quarters with two polarization choices."""
    for x, y in (("electric", None), (None, "magnetic"), ("magnetic", "electric"), ("electric", "magnetic")):
        result = fiber.solve(wavelength=1.55e-6, target_index=1.4475, order=2, symmetry_x=x, symmetry_y=y)
        np.testing.assert_allclose(result.effective_indices, 1.447483007, rtol=0, atol=3e-7)


@pytest.mark.parametrize("order", [1, 2])
def test_periodic_traces(order):
    """Reverse the global orientation of one seam and exercise companion variables."""
    mesh = fem.sector_mesh(core_radius=1e-6, outer_radius=2e-6, sectors=4, resolution=4)
    permutation = np.arange(len(mesh.points))
    vertices = np.unique(mesh.cells[:, :3])
    face = vertices[mesh.points[vertices, 0] == 0]
    permutation[face] = face[::-1]
    reversed_mesh = fem.FunctionSpace(points=mesh.points[permutation], cells=permutation[mesh.cells])
    options = dict(rotation=fem.Rotation(sectors=4, harmonic=1), wavelength=1.55e-6, target_index=0.96, order=order)
    reference = fem.solve_vector_modes(space=mesh, refractive_index=1, **options)
    for permittivity in ([1, 1, 1], np.eye(3)):
        result = fem.solve_vector_modes(space=reversed_mesh, permittivity=permittivity, **options)
        np.testing.assert_allclose(result.effective_indices, reference.effective_indices, rtol=0, atol=1e-9)
    # First TE11 cutoff is the first positive zero of J1'.
    if order == 2:
        np.testing.assert_allclose(reference.effective_indices, np.sqrt(1 - (1.84118378134 * 1.55 / (4 * np.pi)) ** 2), atol=2e-6, rtol=0)


def test_sector_limits(fiber):
    """Reject inconsistent symmetry assumptions and continue within one class."""
    with pytest.raises(ValueError):
        fem.Rotation(sectors=1)
    cyclic = fem.Rotation(sectors=6, harmonic=-1)
    settings = dict(target_index=1.4475, rotation=cyclic)
    for option in (dict(symmetry_x="electric"), dict(pml_thickness=1e-6), dict(bend_radius=1e-3)):
        with pytest.raises(ValueError):
            fiber.solve(**settings, wavelength=1.55e-6, **option)
    results = fiber.sweep(**settings, wavelengths=[1.55e-6, 1.551e-6], warm_start=True)
    assert results[-1].recycled_vectors == 1


@pytest.fixture
def ports():
    """TE10 and TE01 in two media with a common conducting rectangle."""
    mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
    solver = fem.MaxwellSolver(space=mesh, order=2)
    return [solver.solve(wavelength=1.55e-6, target_index=n - 0.05, count=2, refractive_index=n, rtol=1e-10) for n in (1.45, 2)]


def test_eme_interface(ports):
    """Verify modal Fresnel power and the full two-sided unitary matrix."""
    a, b = ports
    result = fem.eigenmode_expansion(sections=ports, lengths=[0, 0])
    expected = abs((a.effective_indices - b.effective_indices) / (a.effective_indices + b.effective_indices)) ** 2
    np.testing.assert_allclose(result.reflection, np.diag(expected), atol=1e-9)
    np.testing.assert_allclose(result.transmission, np.diag(1 - expected), atol=1e-9)
    np.testing.assert_allclose(result.scattering.conj().T @ result.scattering, np.eye(4), atol=1e-10)
    assert result.mismatch.max() < 1e-6


def test_eme_resonator(ports):
    """Compare multiple internal reflections to the Airy solution."""
    a, b = ports
    uniform = fem.eigenmode_expansion(sections=[a], lengths=[3e-6])
    np.testing.assert_allclose(uniform.scattering[2:, :2], np.diag(np.exp(2j * np.pi * a.effective_indices * 3 / 1.55)), atol=1e-8)
    reflectance = abs((a.effective_indices - b.effective_indices) / (a.effective_indices + b.effective_indices)) ** 2
    for length in (0, 1.3e-6, 3e-6):
        result = fem.eigenmode_expansion(sections=[a, b, a], lengths=[0, length, 0])
        expected = 1 / (1 + 4 * reflectance * np.sin(2 * np.pi * b.effective_indices.real * length / a.wavelength) ** 2 / (1 - reflectance) ** 2)
        np.testing.assert_allclose(result.transmission, np.diag(expected), atol=1e-9)
        np.testing.assert_allclose(result.power_error, 0, atol=1e-12)


def test_eme_rejections(ports):
    """Reject incompatible cross sections and unphysical propagation lengths."""
    for lengths in ([-1, 0], [1], [0, np.nan]):
        with pytest.raises(ValueError):
            fem.eigenmode_expansion(sections=ports, lengths=lengths)
    for options in (dict(refractive_index=1.5 + 0.01j), dict(refractive_index=1.5, pml_thickness=0.1e-6), dict(permittivity=[[2, 0, 0.1], [0, 2, 0], [0.1, 0, 2]])):
        mode = fem.solve_vector_modes(space=ports[0].space, wavelength=1.55e-6, target_index=1.4, **options)
        with pytest.raises(ValueError):
            fem.eigenmode_expansion(sections=[mode], lengths=[1e-6])
