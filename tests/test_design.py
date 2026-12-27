"""Cross-check tensor modes, mirrors, continuation and optical design controls."""

import numpy as np
import pytest
import OptiFEM as fem


def test_tilted_crystal():
    """Compare xz coupling with a separate trigonometric Galerkin expansion."""
    optimize = pytest.importorskip("scipy.optimize")
    # PEC x walls give Ex cosine and Ey, Ez sine series. The y index is one.
    # Integrate each normalized cosine against each sine on the x interval.
    harmonics = 30
    cosine = np.arange(harmonics + 1)[:, None]
    sine = np.arange(1, harmonics + 1)[None, :]
    cross = 4 * sine / np.pi / np.where((sine + cosine) % 2, sine**2 - cosine**2, np.inf)
    cross[0] /= np.sqrt(2)
    horizontal = np.diag(sine[0] * 1.55 / 2)
    vertical = 1.55 / 4
    derivative = np.vstack((np.zeros(harmonics), horizontal))
    identity = np.eye(harmonics)

    def determinant(index):
        """Return the determinant sign of the physical curl-curl equation."""
        xx = np.eye(harmonics + 1) * (2.25 - vertical**2 - index**2)
        yy = identity * (2.25 - index**2) - horizontal**2
        zz = identity * (2.4 - vertical**2) - horizontal**2
        xy = vertical * derivative
        xz = 0.35 * cross - 1j * index * derivative
        yz = -1j * index * vertical * identity
        matrix = np.block([[xx, xy, xz], [xy.T, yy, yz], [xz.conj().T, yz.conj().T, zz]])
        return np.linalg.slogdet(matrix)[0].real

    reference = optimize.brentq(determinant, 1.33, 1.5)
    errors = []
    for divisions in (4, 8, 12):
        mesh = fem.rectangle_mesh(size=(1e-6, 2e-6), shape=(divisions, 2 * divisions))
        tensor = np.array([[2.25, 0, 0.35], [0, 2.25, 0], [0.35, 0, 2.4]])
        result = fem.solve_vector_modes(space=mesh, permittivity=tensor.T, target_index=1.42, wavelength=1.55e-6, order=2, assembly_workers=2)
        errors.append(abs(result.effective_indices[0] - reference))
        assert np.max(abs(result.electric[:, 2])) > 0.04
    assert errors[-1] < 1e-7 and np.all(np.diff(errors) < 0)


@pytest.mark.parametrize("order", [1, 2])
def test_tensor_limit(order):
    """Check fields and propagation indices in a complex bent anisotropic guide."""
    mesh = fem.rectangle_mesh(size=(2e-6, 1e-6), shape=(8, 4))
    settings = dict(space=mesh, wavelength=1.55e-6, target_index=1.42, order=order, bend_radius=10e-6, pml_thickness=(0.25e-6, 0))
    diagonal = np.array([2.2, 2.25 + 0.001j, 2.5])
    standard = fem.solve_vector_modes(**settings, permittivity=diagonal)
    tensors = np.tile(np.diag(diagonal), (len(mesh.cells), 1, 1))
    full = fem.solve_vector_modes(**settings, permittivity=tensors[::-1])
    np.testing.assert_allclose(full.effective_indices, standard.effective_indices, atol=1e-9, rtol=0)
    np.testing.assert_allclose(full.physical_power, standard.physical_power, rtol=1e-6, atol=0)
    np.testing.assert_allclose(abs(full.overlap(other=standard)), 1, atol=1e-8)
    with pytest.raises(ValueError):
        fem.solve_vector_modes(**settings, permittivity=np.ones((3, 4)))


def test_crystal_regions():
    """Exercise all tensor components and a dispersive mixed material sweep."""
    crystal = fem.AnisotropicMaterial.uniaxial(ordinary_index=1.5, extraordinary_index=1.6, optical_axis=(1, 2, 3))
    tensor = crystal(wavelength=1.55e-6).astype(complex)
    tensor[1, 0] += 0.01j
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1.4, resolution=8)
    guide.add_rectangle(name="core", width=1e-6, height=0.6e-6, material=fem.AnisotropicMaterial(permittivity=lambda wave: tensor + wave * np.eye(3)))
    results = guide.sweep(wavelengths=[1.55e-6, 1.551e-6], target_index=1.4, warm_start=True)
    assert results[-1].recycled_vectors == 1
    assert abs(results[-1].effective_indices.imag[0]) > 1e-7
    with pytest.raises(ValueError):
        guide.mesh().refractive_index(wavelength=1e-6)
    with pytest.raises(ValueError):
        fem.AnisotropicMaterial.uniaxial(ordinary_index=1, extraordinary_index=2, optical_axis=(0, 0, 0))


@pytest.mark.parametrize("width", [0, (0.25e-6, 0)])
def test_mirrors(width):
    """TE10 has an x magnetic mirror and a y electric mirror."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=16)
    settings = dict(wavelength=1.55e-6, target_index=0.92, order=2, pml_thickness=width)
    full = guide.solve(**settings)
    quarter = guide.solve(**settings, symmetry_x="magnetic", symmetry_y="electric")
    assert len(quarter.space.cells) * 4 == len(full.space.cells)
    np.testing.assert_allclose(quarter.effective_indices, full.effective_indices, rtol=0, atol=1e-6)
    np.testing.assert_allclose(4 * quarter.effective_area, full.effective_area, rtol=1e-4, atol=0)
    with pytest.raises(ValueError):
        guide.solve(**settings, symmetry_x="magnetic", bend_radius=5e-6)
    with pytest.raises(ValueError):
        guide.solve(**settings, symmetry_y="invalid")


def test_recycling():
    """Check independent cold solves and block continuation for both sweep types."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=12)
    settings = dict(wavelengths=[1.55e-6, 1.551e-6, 1.552e-6], target_index=0.92, order=2)
    cold = guide.sweep(**settings)
    warm = guide.sweep(**settings, warm_start=True)
    assert [mode.recycled_vectors for mode in warm] == [0, 1, 1]
    assert warm[-1].iterations < cold[-1].iterations
    np.testing.assert_allclose([r.effective_indices for r in cold], [r.effective_indices for r in warm], rtol=0, atol=1e-9)
    with pytest.raises(ValueError):
        guide.sweep(**settings, workers=2, warm_start=True)
    bends = guide.sweep_bending_radius(radii=[10e-6, 10.01e-6], wavelength=1.55e-6, target_index=0.7, count=3, warm_start=True)
    assert bends[-1].recycled_vectors == 3


def test_sensitivity():
    """Compare the TE10 derivatives to the conducting rectangle dispersion law."""

    def solve(*, width, index):
        """Solve at a width in m and a real background index."""
        mesh = fem.rectangle_mesh(size=(width, 1e-6), shape=(12, 6))
        return fem.solve_vector_modes(space=mesh, refractive_index=index, wavelength=1.55e-6, target_index=0.92, order=2)

    exact = np.sqrt(1 - (1.55 / 4) ** 2)
    derivatives = fem.sensitivity(solve=solve, parameters=dict(width=2e-6, index=1.0), steps=dict(width=2e-9, index=0.001))
    np.testing.assert_allclose(derivatives["width"].effective_indices, (1.55 / 4) ** 2 / (2e-6 * exact), rtol=2e-5)
    np.testing.assert_allclose(derivatives["index"].effective_indices, 1 / exact, rtol=1e-6)
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=12)
    derivative = guide.sensitivity(steps={"wavelength": 1e-9}, wavelength=1.55e-6, target_index=0.92, order=2)["wavelength"]
    np.testing.assert_allclose(derivative.effective_indices, -1.55e-6 / (16e-12 * exact), rtol=1e-5)
    assert derivative.confidence.min() > 0.99 and not derivative.connectivity_changed
    with pytest.raises(ValueError):
        guide.sensitivity(steps={"wavelength": 0}, wavelength=1.55e-6, target_index=0.92)


def test_auto_pml():
    """Compare an automatically selected absorber with the outgoing slab root."""
    guide = fem.Waveguide(size=(1.6e-6, 100e-9), background=3.48)
    for side in (-1, 1):
        guide.add_rectangle(name=str(side), width=200e-9, height=100e-9, position=(side * 300e-9, 0), material=1.44)
    settings = dict(wavelength=1.55e-6, target_index=3.2, order=2, thicknesses=[(0.6e-6, 0), (0.8e-6, 0)], strengths=[3, 4], resolutions=[20, 32, 48], index_tolerance=1e-4, loss_tolerance=400)
    settings["relative_loss_tolerance"] = 0.01
    result = guide.optimize_pml(**settings)
    assert all(check.relative_loss_change <= 0.01 for check in result.verification.checks)
    assert result.verification.converged
    assert min(result.scores, key=lambda item: item[-1])[:2] == (result.thickness, result.strength)
    np.testing.assert_allclose(result.verification.modes.loss_db_per_m, 78833.640895, rtol=0.003)
    assert guide.size == (1.6e-6, 100e-9)
    settings.update(strengths=[4])
    accepted = guide.solve(**settings, pml="auto")
    np.testing.assert_allclose(accepted.effective_indices, 3.195999519429679 + 0.002238974294788j, atol=2e-5, rtol=0)
    settings.update(loss_tolerance=1e-7)
    with pytest.raises(RuntimeError, match="unresolved"):
        guide.solve(**settings, pml="auto")
    with pytest.raises(ValueError):
        guide.optimize_pml(**(settings | {"strengths": [-1]}))


def test_thermal_adjoint():
    """Check a volume-preserving direction on unequal tetrahedra."""
    mesh = fem.box_mesh(size=(1, 1, 1), shape=(5, 4, 4), grading=(2, 1, 1))
    loads = np.zeros(len(mesh.points))
    loads[-1] = 1
    inputs = dict(space=mesh, sink="x_min", conductivity=(1, 10), load=loads, fraction=0.4)
    baseline = fem.thermal_topology(**inputs, iterations=0)
    direction = np.random.default_rng(42).normal(size=len(mesh.cells))
    direction -= np.average(direction, weights=mesh.measures)
    step = 1e-5
    plus, minus = [fem.thermal_topology(**inputs, iterations=0, initial=0.4 + sign * step * direction).history[0] for sign in (1, -1)]
    np.testing.assert_allclose(baseline.gradient @ direction, (plus - minus) / (2 * step), rtol=1e-6)
    result = fem.thermal_topology(**inputs, iterations=8)
    np.testing.assert_allclose(np.average(result.density, weights=mesh.measures), 0.4)
    assert np.all((result.density >= 0) & (result.density <= 1))
    assert np.all(np.diff(result.history) < 0)
    assert result.history[-1] < 0.9 * baseline.history[0]
