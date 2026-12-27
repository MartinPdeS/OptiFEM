"""Conformity, label transfer and finite-box slab eigenvalue checks."""

from math import pi, sqrt, tan, tanh

import numpy as np
import pytest

from OptiFEM import Waveguide, solve_modes
from OptiFEM.geometries import MultilayerWaveguide, RibWaveguide
from OptiFEM.layer_mesh import layer_mesh
from OptiFEM.mesh_checks import validate_mesh


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1.0])
@pytest.mark.parametrize("ny", [9, 10])
def test_symmetric_grading(scale, ny):
    guide = Waveguide(size=(4 * scale, 2 * scale), background=1.44)
    mesh = layer_mesh(guide=guide, shape=(5, ny), growth=1.5, layers=3)
    space = mesh.space
    report = validate_mesh(points=space.points, cells=space.cells, require_positive=True, expected_measure=8 * scale**2)
    assert report["cells"] == 10 * ny and report["boundary_facets"] == 2 * (ny + 5)
    widths = np.diff(np.unique(space.points[:, 1]))
    np.testing.assert_allclose(widths, widths[::-1], rtol=2e-14)
    np.testing.assert_allclose(widths[1:5] / widths[:4], [1.5, 1.5, 1.5, 1])
    np.testing.assert_allclose(np.diff(np.unique(space.points[:, 0])), 0.8 * scale, atol=0)
    assert space.region_names == ("background",)
    assert np.all(mesh.labels == 0)


def test_labeled_interfaces():
    guide = Waveguide(size=(4e-6, 3e-6), background=1)
    guide.add_rectangle(name="film", width=5e-6, height=0.1e-6, position=(0, 0.2e-6), material=1.5)
    guide.add_rectangle(name="rib", width=0.5e-6, height=1e-6, position=(0.5e-6, 0), material=2.1)
    mesh = layer_mesh(guide=guide, shape=(7, 11))
    space = mesh.space
    assert mesh.names == space.region_names == ("background", "film", "rib")
    np.testing.assert_array_equal(mesh.labels, space.cell_labels)
    np.testing.assert_allclose(np.bincount(mesh.labels, weights=space.measures) * 1e12, [11.15, 0.35, 0.5])
    np.testing.assert_allclose(mesh.refractive_index(wavelength=1.55e-6), np.array([1.0, 1.5, 2.1])[mesh.labels])
    validate_mesh(points=space.points, cells=space.cells, require_positive=True, expected_measure=12e-12)
    repeat = layer_mesh(guide=guide, shape=(7, 11), growth=1)
    np.testing.assert_array_equal(mesh.labels, repeat.labels)
    np.testing.assert_array_equal(space.cells, repeat.space.cells)
    with pytest.raises(ValueError, match="intervals"):
        layer_mesh(guide=guide, shape=(2, 11))
    guide.add_rectangle(name="cover", width=4e-6, height=3e-6, material=1.0)
    with pytest.raises(ValueError, match="film"):
        layer_mesh(guide=guide, shape=(7, 11))


def test_small_films_keep_a_row_each():
    guide = Waveguide(size=(1, 1), background=1)
    guide.add_rectangle(name="bottom", width=1, height=0.0002, position=(0, -0.49), material=1.5)
    guide.add_rectangle(name="top", width=1, height=0.0002, position=(0, 0.49), material=1.5)
    mesh = layer_mesh(guide=guide, shape=(2, 5))
    np.testing.assert_array_equal(np.bincount(mesh.labels), [12, 4, 4])
    np.testing.assert_allclose(np.bincount(mesh.labels, weights=mesh.space.measures), [0.9996, 0.0002, 0.0002])
    guide.add_rectangle(name="outside", width=1, height=0.1, position=(0, 1), material=1.5)
    with pytest.raises(ValueError, match="outside"):
        layer_mesh(guide=guide, shape=(2, 5))


def test_builtin_continuous_layers():
    guide = MultilayerWaveguide(size=(2e-6, 1e-6), layers=[(0.1e-6, 1.5), (0.2e-6, 2)])
    mesh = layer_mesh(guide=guide, shape=(4, 20))
    np.testing.assert_allclose(np.bincount(mesh.labels, weights=mesh.space.measures) * 1e12, [1.4, 0.2, 0.4])
    guide = RibWaveguide(size=(2e-6, 1e-6), width=0.5e-6, height=0.3e-6, slab_height=0.1e-6, core=2)
    mesh = layer_mesh(guide=guide, shape=(4, 20))
    np.testing.assert_allclose(np.bincount(mesh.labels, weights=mesh.space.measures) * 1e12, [1.7, 0.2, 0.1])


def test_refuse_unsupported_geometry():
    with pytest.raises(TypeError):
        layer_mesh(guide=None, shape=(8, 8))
    guide = Waveguide(size=(1, 1), background=1)
    guide.add_circle(name="disk", radius=0.25, material=2)
    with pytest.raises(ValueError, match="rectangle"):
        layer_mesh(guide=guide, shape=(8, 8))
    guide = Waveguide(size=(1, 1), background=1)
    guide.add_rectangle(name="thin", width=1, height=1e-16, material=2)
    with pytest.raises(ValueError, match="too close"):
        layer_mesh(guide=guide, shape=(8, 8))


@pytest.mark.parametrize("option", [dict(shape=(0, 3)), dict(shape=(True, 4)), dict(shape=(3,)), dict(growth=0.9), dict(growth=np.inf), dict(growth=1e100), dict(layers=False), dict(max_triangles=127), dict(shape=(10**10, 1))])
def test_invalid_layer_settings(option):
    guide = Waveguide(size=(1, 1), background=1)
    with pytest.raises(ValueError):
        layer_mesh(guide=guide, **({"shape": (8, 8)} | option))


def test_slab_mode_at_equal_cost():
    """Compare the fundamental scalar mode with a separated Dirichlet solution."""
    width, height, radius = 4e-6, 6e-6, 0.2e-6
    wavelength = 1.55e-6
    high, low = 3.45, 1.44
    k = 2 * pi / wavelength
    frequency = k * radius * sqrt(high**2 - low**2)
    left, right = 0, min(pi / 2, frequency)
    for _ in range(60):
        u = (left + right) / 2
        v = sqrt(frequency**2 - u**2)
        if u * tan(u) > v / tanh(v * (height / (2 * radius) - 1)):
            right = u
        else:
            left = u
    reference = sqrt(high**2 - (u / (k * radius)) ** 2 - (pi / (k * width)) ** 2)
    guide = Waveguide(size=(width, height), background=low)
    guide.add_rectangle(name="core", width=width, height=2 * radius, material=high)
    previous = np.inf
    for nx, ny in [(20, 30), (30, 45), (40, 60)]:
        errors = []
        for growth in (1, 1.3):
            mesh = layer_mesh(guide=guide, shape=(nx, ny), growth=growth)
            assert len(mesh.space.cells) == 2 * nx * ny
            indices = mesh.refractive_index(wavelength=wavelength)
            assert not indices.imag.any()
            effective, _ = solve_modes(space=mesh.space, wavelength=wavelength, refractive_index=indices.real)
            errors.append(abs(effective[0] - reference))
        print(f"{2 * nx * ny:5d} triangles   uniform {errors[0]:.8f}   graded {errors[1]:.8f}")
        assert errors[1] < 0.75 * errors[0] and errors[1] < previous
        previous = errors[1]
    assert previous < 0.011
