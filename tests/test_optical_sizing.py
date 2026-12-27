"""Common optical grid limits and independent finite-box references."""

from math import pi, sqrt, tan, tanh

import numpy as np
import pytest
from scipy.optimize import brentq

from OptiFEM import Waveguide
from OptiFEM.optical_sizing import plan_optical_mesh, solve_optical_sweep


WAVES = [1.31e-6, 1.55e-6]


def test_dispersive_skin_depth_and_gaps():
    guide = Waveguide(size=(2e-6, 1.5e-6), background=1.44)
    for position, name in [(-0.21e-6, "left"), (0.21e-6, "right")]:
        guide.add_rectangle(name=name, width=0.4e-6, height=0.5e-6, position=(position, 0), material=lambda w: 1.7 + (4j if w > 1.5e-6 else 0))
    plan = plan_optical_mesh(guide=guide, wavelengths=WAVES)
    assert plan.geometry == pytest.approx((10e-9, 0.25e-6))
    assert plan.scales[0].evanescent == pytest.approx(WAVES[0] / (6 * pi * sqrt(1.7**2 - 1.44**2)))
    assert plan.scales[1].phase == pytest.approx(WAVES[0] / (1.7 * 8))
    assert plan.scales[1].attenuation is None
    depth = WAVES[1] / (2 * pi * 4)
    assert plan.scales[-1].attenuation == pytest.approx(depth / 3)
    assert plan.maximum_step == pytest.approx((10e-9, depth / 3))
    with pytest.raises(ValueError, match="Lossy"):
        solve_optical_sweep(guide=guide, wavelengths=WAVES, atol=1e-3)


def test_discrete_fundamental_sweep():
    guide = Waveguide(size=(2e-6, 1.5e-6), background=1.44)
    guide.add_rectangle(name="core", width=2e-6, height=0.5e-6, material=1.65)
    sweep = solve_optical_sweep(guide=guide, wavelengths=WAVES, atol=1e-3)
    assert sweep.converged
    assert [level.consecutive_passes for level in sweep.history] == [0, 1, 2]
    first, middle, last = sweep.history
    assert first.triangles == sweep.plan.triangles and first.nodes == sweep.plan.nodes
    assert min(last.overlaps) > 0.999 and min(last.gaps) > 0
    assert last.triangles == 16 * first.triangles
    space = sweep.section.space
    assert sweep.fields.shape == (last.nodes, 2)
    np.testing.assert_allclose(np.sum(sweep.fields * (space.mass() @ sweep.fields), axis=0), 1)
    for j, wavelength in enumerate(WAVES):
        # Even slab solution, with Dirichlet walls at y = ±3a.
        ka = 2 * pi * 0.25e-6 / wavelength
        v = ka * sqrt(1.65**2 - 1.44**2)

        def characteristic(u, v=v):
            w = sqrt(v**2 - u**2)
            return u * tan(u) - w / tanh(2 * w)

        u = brentq(characteristic, 0, min(pi / 2, v) - 1e-10)
        reference = sqrt(1.65**2 - (u / ka) ** 2 - (wavelength / 4e-6) ** 2)
        errors = [abs(level.indices[j] - reference) for level in (first, middle, last)]
        assert errors[2] < errors[1] / 3 < errors[0] / 9
        assert errors[2] < 8e-5


def test_status_and_limits():
    guide = Waveguide(size=(2e-6, 1.5e-6), background=1.5)
    options = dict(guide=guide, wavelengths=WAVES, atol=1e-3)
    plan = plan_optical_mesh(guide=guide, wavelengths=WAVES)
    denied = solve_optical_sweep(**options, max_triangles=plan.triangles - 1)
    assert denied.status == "budget_reached" and denied.section is None and not denied.history
    partial = solve_optical_sweep(**options, max_triangles=plan.triangles)
    assert partial.status == "budget_reached" and len(partial.history) == 1
    assert solve_optical_sweep(**options, max_iterations=2).status == "target_not_reached"
    assert solve_optical_sweep(**options, minimum_gap=1.0).status == "mode_unresolved"
    assert solve_optical_sweep(**options, minimum_overlap=1.0).status == "mode_unresolved"


@pytest.mark.parametrize("waves", [[], [-1], [float("inf")], [True], 1.55e-6])
def test_bad_wavelengths(waves):
    with pytest.raises(ValueError):
        plan_optical_mesh(guide=Waveguide(size=(1, 1), background=1.5), wavelengths=waves)


def test_bad_controls_and_geometry():
    guide = Waveguide(size=(1e-6, 2e-6), background=1.5)
    for options in (dict(phase_samples=0), dict(decay_samples=True), dict(feature_intervals=-1), dict(max_triangles=0), dict(minimum_gap=0), dict(minimum_overlap=2)):
        with pytest.raises(ValueError):
            solve_optical_sweep(guide=guide, wavelengths=WAVES, atol=1e-4, **options)
    guide.add_circle(name="disc", radius=1e-7, material=1.6)
    with pytest.raises(ValueError, match="rectangular"):
        plan_optical_mesh(guide=guide, wavelengths=WAVES)
