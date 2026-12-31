"""Cross-section feedback controls and manufactured plane strain."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.guided_feedback import PlaneStrain, ScalarLaw, solve_guided_feedback


def test_plane_strain():
    mesh = fem.rectangle_mesh(size=(2, 1), shape=(9, 7))
    system = PlaneStrain(space=mesh, young=1e9, poisson=0.25, expansion=1e-5, clamp="y_min")
    assert np.max(abs(system.solve(rise=np.zeros(len(mesh.points))))) == 0
    # Virtual extension v=(0,y-ymin) is admissible. The exact mean
    # vertical stress is zero since every other edge is traction-free.
    u = system.solve(rise=np.ones(len(mesh.points)) * 5)
    np.testing.assert_allclose(system.solve(rise=np.ones(len(mesh.points)) * 10), 2 * u, rtol=1e-10, atol=1e-16)
    grad = fem.AffineElements(space=mesh).gradient(values=u)
    strain = grad[:, 1, 1] + 0.25 / 0.75 * grad[:, 0, 0]
    assert np.average(strain, weights=mesh.measures) == pytest.approx(5e-5 * 1.25 / 0.75, rel=1e-10)


@pytest.fixture
def guide():
    model = fem.Waveguide(size=(4e-6, 3e-6), background=1.44, resolution=10)
    model.add_rectangle(name="core", width=1.5e-6, height=0.75e-6, material=1.8 + 1e-5j)
    mesh = model.mesh(fit_interfaces=True)
    return dict(section=mesh, wavelength=1.55e-6, power=0.01, target_index=1.7, conductivity=1.4, thermo_optic=1e-4, heat_boundaries=[("fixed", 293.15, 0)] * 4)


@pytest.mark.parametrize("motion", ["fixed", "move", "remesh"])
def test_balance(guide, motion):
    result = solve_guided_feedback(**guide, motion=motion, expansion=1e-5, heat_refine=True, solid_refine=True)
    assert result["absorbed"] > 0
    assert result["absorbed"] == pytest.approx(result["deposited"], rel=2e-6)
    assert result["frames"][0]["temperature"].max() > 293.15
    assert result["counts"]["heat"] > len(guide["section"].space.cells)
    assert max(result["history"][0][-1].values()) <= 1
    assert result["modes"].physical_power[0] == pytest.approx(guide["power"], rel=1e-10)
    if motion == "move":
        np.testing.assert_allclose(result["mesh"].points - guide["section"].space.points, result["fields"]["solid"], atol=1e-15)
    if motion == "remesh":
        assert len(result["mesh"].cells) > len(guide["section"].space.cells)


def test_custom_time(guide):
    guide.update(duration=2e-9, steps=2, heat_substeps=2, laws=[ScalarLaw(name="reservoir", conductivity=2, reaction=1e9, source=1e15, substeps=4, return_gain=1e9, refine=True)])
    result = solve_guided_feedback(**guide)
    expected = 1e6 * (1 - (1 + 1e-9 / 4 * 1e9 / 1e6) ** -8)
    np.testing.assert_allclose(result["fields"]["reservoir"], expected, rtol=1e-5)
    assert result["frames"][0]["time"] == 1e-9


def test_zero_absorption_and_current(guide):
    guide.update(conversion=0.0, motion="move", expansion=1e-5)
    cold = solve_guided_feedback(**guide)
    assert cold["absorbed"] > 0 and cold["deposited"] == 0
    assert np.max(abs(cold["fields"]["solid"])) == 0
    current = (2, 0, [("fixed", 1), ("fixed", 0), ("free", 0), ("free", 0)])
    hot = solve_guided_feedback(**guide, current=current)
    assert hot["joule"] == pytest.approx(1.5, rel=1e-9)
    assert hot["frames"][0]["temperature"].max() > 293.15
