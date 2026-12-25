"""Independent references for fitted elements, bends, tracking and verification."""

from dataclasses import replace
from itertools import permutations
import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import geometries as geo
from OptiFEM.tracking import _assignment


def test_fitted_he11():
    """Compare the polarization pair to the infinite-cladding PyFiberModes root."""
    errors = []
    for degree in (1, 2):
        fiber = geo.StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6, core=np.hypot(1.444023621703261, 0.14), cladding=1.444023621703261, resolution=3, geometry_order=degree)
        solution = fiber.solve(wavelength=1550e-9, target_index=1.4475, count=2, order=2)
        errors.append(np.max(abs(solution.effective_indices - 1.447483006982195)))
        np.testing.assert_allclose(solution.normalized().physical_power, 1, rtol=1e-12)
    assert errors[1] < 5e-8 and errors[1] < errors[0] / 100
    weights = solution._samples[0]
    assert np.ptp(weights[0]) > 1e-6
    np.testing.assert_allclose(weights.sum(axis=0), 1, atol=1e-14)
    with pytest.raises(ValueError):
        fiber.add_circle(name="unexpected", radius=1e-6, material=1)


@pytest.mark.parametrize("order", [1, 2])
def test_affine_limit(order):
    """Quadratic geometry at edge midpoints must reproduce affine eigenvalues."""
    space = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(8, 4))
    settings = dict(wavelength=1.55e-6, refractive_index=1, target_index=0.92, order=order)
    straight = fem.solve_vector_modes(space=space, **settings)
    fitted = fem.solve_vector_modes(space=space.quadratic(), **settings)
    np.testing.assert_allclose(straight.effective_indices, fitted.effective_indices, atol=1e-10, rtol=0)
    np.testing.assert_allclose(straight.power, fitted.power, atol=0, rtol=1e-7)


def test_annular_guide():
    """Compare Ey with the exact cylindrical Bessel boundary determinant."""
    special = pytest.importorskip("scipy.special")
    optimize = pytest.importorskip("scipy.optimize")
    vacuum = 2 * np.pi / 1.55
    inner, outer = 2 * vacuum, 4 * vacuum

    def determinant(nu):
        """Return the Dirichlet determinant for radii of two and four micrometers."""
        return special.jv(nu, inner) * special.yv(nu, outer) - special.yv(nu, inner) * special.jv(nu, outer)

    expected = optimize.brentq(determinant, 0.9 * 3 * vacuum, 1.05 * 3 * vacuum) / (3 * vacuum)
    errors = []
    for n in (4, 8, 16):
        guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=2 * n)
        modes = guide.solve(wavelength=1.55e-6, target_index=0.96, order=2, bend_radius=3e-6)
        errors.append(abs(modes.effective_indices[0] - expected))
    assert errors[-1] < 5e-8 and np.all(np.diff(np.log2(errors)) < -3.8)
    rotated = fem.Waveguide(size=(1e-6, 2e-6), background=1, resolution=32)
    result = rotated.solve(wavelength=1.55e-6, target_index=0.96, order=2, bend_radius=3e-6, bend_angle=np.pi / 2)
    np.testing.assert_allclose(result.effective_indices, expected, rtol=0, atol=5e-8)


def test_bend_sweep_and_pml():
    """Compare the straight limit with and without a complex coordinate stretch."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=12)
    settings = dict(wavelength=1550e-9, target_index=0.92, order=2)
    for width in (0, (0.25e-6, 0)):
        straight = guide.solve(**settings, pml_thickness=width)
        sweep = guide.sweep_bending_radius(radii=[1.0, 20e-6, 10e-6], workers=2, pml_thickness=width, **settings)
        np.testing.assert_allclose(sweep[0].effective_indices, straight.effective_indices, rtol=0, atol=1e-8)
        assert sweep[-1].tracking_confidence.min() > 0.9
        assert sweep[0].space is sweep[-1].space
    with pytest.raises(ValueError):
        guide.solve(**settings, bend_radius=1e-6)
    with pytest.raises(ValueError):
        guide.sweep_bending_radius(**settings, radii=[0])


def test_assignment_and_degeneracy():
    """Check global assignment against exhaustive permutations and rotated bases."""
    scores = np.array([[0.9, 0.8, 0], [0.85, 0.1, 0.05], [0, 0, 0.95]])
    order = _assignment(scores=scores)
    assert scores[np.arange(3), order].sum() == max(scores[np.arange(3), list(p)].sum() for p in permutations(range(3)))
    guide = fem.Waveguide(size=(2e-6, 2e-6), background=1, resolution=8)
    modes = guide.solve(wavelength=1550e-9, target_index=0.92, order=2, count=2)
    pair = replace(modes, effective_indices=np.array([0.92, 0.92]), _samples=None)
    rotation = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    rotated = replace(pair, electric=pair.electric @ rotation, magnetic=pair.magnetic @ rotation)
    result = fem.track_modes(results=[pair, rotated], minimum_overlap=0.9999)[1]
    np.testing.assert_allclose(result.tracking_confidence, 1, atol=1e-12)
    shuffled = modes._transform(order=np.array([1, 0]), scale=np.array([-1j, 1j]))
    aligned = fem.track_modes(results=[modes, shuffled])[1]
    np.testing.assert_allclose(aligned.electric, modes.electric, atol=1e-12)
    missing = replace(pair, electric=np.zeros_like(pair.electric))
    with pytest.raises(ValueError):
        fem.track_modes(results=[pair, missing])


def test_verification():
    """Require independent passes and report failures for unresolved quantities."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=8)
    settings = dict(wavelength=1550e-9, target_index=0.92, order=2)
    result = guide.verify(**settings, index_tolerance=1e-6, domain_factor=None)
    assert result.converged and len(result.checks) == 2 and "Tolerance met" in result.report()
    failed = guide.verify(**settings, index_tolerance=1e-12, check_order=True, pml_thickness=(0.25e-6, 0), loss_tolerance=0.001)
    assert not failed.converged and "FAIL" in failed.report()
    assert [item.name for item in failed.checks[-4:]] == ["order 1", "domain", "PML width", "PML strength"]
    with pytest.raises(ValueError):
        guide.verify(**settings, resolutions=[8, 8, 12])
    with pytest.raises(ValueError):
        guide.verify(**settings, index_tolerance=-1)
    results = fem.parameter_sweep(solve=guide.solve, cases=[settings | {"resolution": n} for n in [8, 12]], track=True)
    assert results[-1].tracking_confidence[0] > 0.95
    with pytest.raises(ValueError):
        fem.track_modes(results=results, minimum_overlap=1)


def test_geometry_catalog():
    """Check every template for resolved regions and conforming exterior edges."""
    box = dict(size=(12e-6, 12e-6), resolution=16)
    core = dict(core=1.5, core_radius=1e-6, **box)
    strip = dict(width=1e-6, height=0.6e-6, core=3.48, **box)
    guides = [
        geo.RingCoreFiber(inner_radius=1e-6, outer_radius=2e-6, core=1.5, **box),
        geo.MulticoreFiber(positions=[(-2e-6, 0), (2e-6, 0)], **core),
        geo.PhotonicCrystalFiber(pitch=2e-6, hole_diameter=0.9e-6, rings=2, **box),
        geo.HollowCoreFiber(core_radius=2e-6, **box),
        geo.AntiresonantFiber(core_radius=2e-6, tube_radius=1e-6, wall_thickness=0.25e-6, tubes=6, **box),
        geo.PANDAFiber(rod_radius=1e-6, offset=3e-6, rod=1.46, **core),
        geo.BowTieFiber(inner=1.5e-6, outer=4e-6, half_angle=0.3, rod=1.46, **core),
        geo.DShapedFiber(outer_radius=4e-6, flat=2e-6, **core),
        geo.StripWaveguide(**strip),
        geo.RibWaveguide(slab_height=0.2e-6, **strip),
        geo.DirectionalCoupler(gap=0.3e-6, **strip),
        geo.SlotWaveguide(gap=0.2e-6, slot=1, **strip),
        geo.MultilayerWaveguide(layers=[(1e-6, 1.5), (0.5e-6, 2)], **box),
        geo.HybridPlasmonicWaveguide(gap=0.1e-6, metal=0.5 + 8j, **strip),
        geo.SuspendedWaveguide(**strip),
        geo.SubwavelengthArray(pitch=1.2e-6, count=3, **strip),
    ]
    for guide in guides:
        mesh = guide.mesh()
        assert len(np.unique(mesh.labels)) == len(mesh.names)
        np.testing.assert_allclose(mesh.space.measures.sum(), 144e-12, rtol=1e-12, atol=0)
        np.testing.assert_allclose(mesh.space.boundary_measures.sum(), 48e-6, rtol=1e-11, atol=0)
    lattice = guides[2].mesh()
    assert len(lattice.names) == 19
    area = lattice.space.measures[lattice.labels > 0].sum()
    np.testing.assert_allclose(area, 18 * np.pi * (0.45e-6) ** 2, rtol=0.021, atol=0)
    graded = geo.GradedIndexFiber(core_radius=2e-6, outer_radius=8e-6, core=1.5, cladding=1.4)
    indices = [model(wavelength=1550e-9).real for model in graded.mesh().models]
    assert np.all(np.diff(indices[1:]) < 0) and indices[-1] > indices[0]


def test_early_mesh_stop():
    """The fourth grid is unnecessary for a converged PEC mode."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=8)
    result = guide.verify(wavelength=1550e-9, target_index=0.92, order=2, resolutions=[8, 12, 16, 24], index_tolerance=1e-6, domain_factor=None, stop_when_stable=True)
    assert result.converged and len(result.checks) == 2
    np.testing.assert_allclose(result.modes.effective_indices, np.sqrt(1 - (1.55 / 4) ** 2), atol=1e-6)
