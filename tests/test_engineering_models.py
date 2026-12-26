"""Validation of layered boxes, phase response, local modes and wavelength routing."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.engineering import heated_phase, layered_box, fiber_taper, lp01_index, difference_ports


def test_layers_and_heat():
    errors = []
    for n in (8, 16, 32):
        mesh = layered_box(size=[20e-6, 2e-6, 1e-6], shape=[n + 1, 7, 3], layers={"y_min": (2, 1e-7, 1.5), "y_max": (1, 2e-7, 1.0)})
        np.testing.assert_allclose(np.diff(np.unique(mesh.points[:, 1]))[[0, 1, -1]], [1e-7, 1.5e-7, 2e-7])
        assert mesh.measures.sum() == pytest.approx(4e-17, abs=1e-28)
        result = heated_phase(mesh=mesh, voltage=0.5, conductivity=1e4, thermal=100, expansion=2.6e-6, young=170e9, poisson=0.22, index=2.4, thermo_optic=1.86e-4, wavelength=1.55e-6)
        assert result["power"] == pytest.approx(0.00025)
        assert result["removed"] == pytest.approx(result["power"])
        assert result["elongation"] > 0
        errors.append(abs(result["mean"] - 1e4 * 0.25 / 1200))
    assert errors[2] < errors[1] < errors[0] and errors[2] < 0.005
    with pytest.raises(ValueError):
        layered_box(size=[1] * 3, shape=[5] * 3, layers={"x_max": (2, 0.5, 2)})


def test_taper():
    setup = dict(wavelength=1.55e-6, aperture=0.14, cladding=1.444)
    radii = np.array([4.1, 3.8, 3.5]) * 1e-6
    theory = [lp01_index(radius=r, **setup) for r in radii]
    result = fiber_taper(positions=[0, 0.001, 0.002], radii=radii, resolution=6, outer_radius=32e-6, **setup)
    assert result["guided"] and np.all(np.diff(result["indices"]) < 0)
    np.testing.assert_allclose(result["indices"], theory, rtol=0, atol=1e-5)


def test_difference_ports():
    np.testing.assert_allclose(difference_ports(size=[2, 1.2], epsilon=np.ones((41, 25)), wavelength=1), [1, 0], atol=1e-10)


@pytest.mark.parametrize("aggregation", ["mean", "worst", "rms"])
def test_wavelength_targets(aggregation):
    mesh = fem.rectangle_mesh(size=(2, 1.2), shape=(14, 10))
    x, y = mesh.points[mesh.cells].mean(1).T
    design = (abs(x - 1) < 0.45) & (y > 0.45)
    settings = dict(mesh=mesh, design=design, background=1, material=2, wavelengths=[0.95, 1.06], radius=0.18, variations=[-0.02, 0.02], aggregation=aggregation)
    with pytest.raises(ValueError):
        fem.PortOptimizer(**settings, targets={2: [1]})
    model = fem.PortOptimizer(**settings, targets={2: [1.0, 0.0], 3: [0.0, 1.0]})
    seed = np.full(design.sum(), 0.37)
    loss, g, p = model.evaluate(variables=seed)
    assert p.shape == (4, 2)
    direction = np.random.default_rng(42).standard_normal(len(seed))
    for h in [1e-4, 5e-5]:
        upper, lower = [model.evaluate(variables=seed + s * h * direction)[0] for s in [1, -1]]
        assert g @ direction == pytest.approx((upper - lower) / (2 * h), rel=2e-5, abs=1e-8)
    states = []
    end = model.optimize(initial=seed, iterations=3, checkpoint=states.append)
    assert end.history[-1] < loss
    again = model.optimize(initial=states[1].variables, iterations=2)
    np.testing.assert_allclose(end.variables, again.variables)


def test_raster():
    from OptiFEM.engineering import raster_permittivity

    mesh = fem.rectangle_mesh(size=(2, 1.2), shape=(12, 8))
    x = mesh.points[mesh.cells, 0].mean(1)
    eps = raster_permittivity(mesh=mesh, epsilon=np.where(x < 1, 1, 3), shape=(25, 17))
    assert np.all(eps[:12] == 1) and np.all(eps[12] == 2) and np.all(eps[13:] == 3)


def test_sheath_refinement():
    case = fem.sheath_study(sample_rate=2e-12, sheath_rates=[1.5e-12] * 2, level=3)
    assert len(case["mesh"].cells) == 12240 and len(case["events"]["time"]) == 27
    assert case["outlet"] == pytest.approx(5e-12, abs=1e-20)
    with pytest.raises(ValueError):
        fem.sheath_study(sample_rate=2e-12, sheath_rates=[1.5e-12] * 2, level=4)
