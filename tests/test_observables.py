"""Analytic beam, propagation, spectral and concurrent Maxwell checks."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import _native


def test_gaussian_beam():
    """Recover a displaced Gaussian radius, matched polarizations and Kerr area."""
    waist = 2e-6
    center = np.array([9e-6, 7e-6])
    space = fem.rectangle_mesh(size=(18e-6, 15e-6), shape=(90, 75))
    points = space.points[space.cells].mean(axis=1)
    beam = np.exp(-np.sum((points - center) ** 2, axis=1) / waist**2)
    electric = beam[:, None, None] * np.array([1.0, 1j, 0])[None, :, None]
    magnetic = electric[:, [1, 0, 2]] * np.array([-1, 1, 1])[None, :, None] / 377
    modes = fem.VectorModes(effective_indices=np.array([1.45]), electric=electric, magnetic=magnetic, residuals=np.zeros(1), wavelength=1550e-9, space=space)
    np.testing.assert_allclose(modes.mode_field_diameters, 2 * waist, rtol=1e-8, atol=0)
    np.testing.assert_allclose(modes.numerical_aperture, modes.wavelength / (np.pi * waist), rtol=1e-8)
    np.testing.assert_allclose(modes.gaussian_overlap(waist=waist, center=center), 1, atol=1e-12)
    np.testing.assert_allclose(modes.gaussian_overlap(waist=waist, center=center, polarization=[1, -1j]), 0, atol=1e-14)
    np.testing.assert_allclose(modes.gaussian_overlap(waist=waist, center=center + [waist, 0], polarization=[1, 1j]), np.exp(-1), rtol=1e-8)
    np.testing.assert_allclose(modes.nonlinear_coefficient(n2=2.6e-20), 2 * 2.6e-20 / (modes.wavelength * waist**2), rtol=1e-8)
    for options in [dict(waist=0), dict(waist=waist, polarization=[0, 0]), dict(waist=waist, center=[1])]:
        with pytest.raises(ValueError):
            modes.gaussian_overlap(**options)


def test_quadrature_and_region_partition():
    """Check normalized HE11 observables on a fitted mesh and propagation of labels."""
    guide = fem.geometries.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=1.450794341054928, resolution=3)
    modes = guide.solve(wavelength=1550e-9, target_index=1.4475, count=2, order=2, assembly_workers=3)
    normalized = modes.normalized(power=0.002)
    assert set(modes.power_fractions) == {"core", "cladding"}
    np.testing.assert_allclose(sum(modes.power_fractions.values()), 1)
    np.testing.assert_allclose(modes.power_fractions["core"], normalized.power_fractions["core"], rtol=1e-12)
    assert np.all(modes.power_fractions["core"] > 0.8)
    core = modes.cell_labels == 1
    np.testing.assert_allclose(modes.power_fraction(region=core), modes.power_fractions["core"])
    np.testing.assert_allclose(modes.confinement_factor(region="core") + modes.confinement_factor(region=~core), 1)
    np.testing.assert_allclose(modes.nonlinear_coefficient(n2=2.6e-20), 2 * np.pi * 2.6e-20 / (modes.wavelength * modes.effective_area), atol=0)
    np.testing.assert_allclose(normalized.nonlinear_coefficient(n2=2.6e-20, region="core"), modes.nonlinear_coefficient(n2=core * 2.6e-20))
    np.testing.assert_allclose(modes.mode_field_diameter, normalized.mode_field_diameter, atol=0, rtol=1e-12)
    np.testing.assert_allclose(modes.mode_field_diameter, 9.28e-6, atol=0, rtol=0.01)
    assert np.all(modes.gaussian_overlap(waist=4.5e-6) > 0.98)
    with pytest.raises(ValueError):
        modes.confinement_factor(region="missing")
    with pytest.raises(ValueError):
        modes.nonlinear_coefficient(n2=[1.0, 2.0])
    with pytest.raises(ValueError):
        modes.confinement_factor(region=[True])


def test_pair_and_pml():
    """Exclude computational cells and test phase splitting for arbitrary pairs."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=12)
    guide.add_rectangle(name="strip", width=0.25e-6, height=1e-6, position=(-0.875e-6, 0), material=1)
    modes = guide.solve(wavelength=1550e-9, target_index=0.92, pml_thickness=(0.25e-6, 0), count=3)
    np.testing.assert_array_equal(modes.power_fractions["strip"], 0)
    np.testing.assert_array_equal(modes.confinement_factor(region="strip"), 0)
    np.testing.assert_array_equal(modes.nonlinear_coefficient(n2=2e-20, region="strip"), 0)
    with pytest.raises(ValueError):
        _ = modes.beat_length
    with pytest.raises(ValueError):
        modes.pair(first=1, second=1)
    synthetic = replace(modes, effective_indices=np.array([1.5, 1.51 + 0.001j, 1.5 + 0.002j]), tracking_confidence=np.array([1, 0.9, 0.8]))
    pair = synthetic.pair(first=2, second=1)
    np.testing.assert_array_equal(pair.tracking_confidence, [0.8, 0.9])
    np.testing.assert_allclose(pair.birefringence, 0.01)
    np.testing.assert_allclose(pair.beat_length, 155e-6)
    np.testing.assert_allclose(pair.coupling_length, 77.5e-6)
    assert np.isinf(synthetic.pair(first=2, second=0).coupling_length)


def test_dispersion_polynomial():
    """Differentiate known cubic branches on a nonuniform wavelength grid."""
    wavelengths = np.array([1.40, 1.47, 1.50, 1.54, 1.59, 1.61, 1.67]) * 1e-6
    offset = (wavelengths - 1.55e-6) * 1e6
    index = 1.45 + 0.03 * offset + 0.01 * offset**2 + 0.005 * offset**3
    curvature = (0.02 + 0.03 * offset) * 1e12
    expected = -wavelengths * curvature / 299792458
    slope = -(curvature + wavelengths * 0.03e18) / 299792458
    table = np.column_stack([index, index * 2 + 1j])
    np.testing.assert_allclose(fem.chromatic_dispersion(wavelengths=wavelengths, effective_indices=table), expected[:, None] * [1, 2], rtol=1e-8, atol=0)
    np.testing.assert_allclose(fem.dispersion_slope(wavelengths=wavelengths, effective_indices=index), slope, rtol=1e-8, atol=0)
    with pytest.raises(ValueError):
        fem.dispersion_slope(wavelengths=wavelengths[:3], effective_indices=index[:3])
    with pytest.raises(ValueError):
        fem.chromatic_dispersion(wavelengths=wavelengths[::-1], effective_indices=index)


@pytest.mark.parametrize("order,geometry", [(1, 1), (2, 1), (1, 2), (2, 2)])
def test_parallel_maxwell_matrices(order, geometry):
    """Check every CSR entry and index under concurrent calls on a shared plan."""
    mesh = fem.fiber_mesh(core_radius=4e-6, outer_radius=32e-6, resolution=3, order=geometry)
    plan = _native.MaxwellPlan(mesh._space, order)
    rng = np.random.default_rng(42)
    mu = 1 + 1j * rng.random((len(mesh.cells), 3))
    eps = (2 + rng.random(mu.shape)) * mu
    serial = plan.assemble(4e6, eps, mu)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(plan.assemble, 4e6, eps, mu, workers) for workers in (2, 4)]
        for future in futures:
            for operator, reference in zip(future.result(), serial):
                for actual, expected in zip(operator.csr(), reference.csr()):
                    np.testing.assert_array_equal(actual, expected)
    for workers in (0, 65):
        with pytest.raises(ValueError):
            plan.assemble(4e6, eps, mu, workers)


def test_threaded_sweeps():
    """Check nested case and assembly worker controls with PML and curvature."""
    guide = fem.geometries.StripWaveguide(width=0.5e-6, height=0.22e-6, core=3.48, size=(3e-6, 2e-6), resolution=16)
    settings = dict(target_index=2.45, pml_thickness=0.4e-6, order=2)
    waves = np.array([1.54e-6, 1.55e-6])
    sweep = guide.sweep(wavelengths=waves, assembly_workers=3, workers=2, **settings)
    bends = guide.sweep_bending_radius(radii=[10e-6, 8e-6], wavelength=waves[0], workers=2, assembly_workers=3, **settings)
    for threaded, serial in [(sweep[0], guide.solve(wavelength=waves[0], **settings)), (bends[0], guide.solve(wavelength=waves[0], bend_radius=10e-6, **settings))]:
        np.testing.assert_allclose(threaded.effective_indices, serial.effective_indices, rtol=1e-12)
        np.testing.assert_allclose(threaded.power_fractions["strip"], serial.power_fractions["strip"])
    for workers in [True, 0, 65, 1.5]:
        with pytest.raises((TypeError, ValueError)):
            guide.solve(wavelength=waves[0], assembly_workers=workers, **settings)
