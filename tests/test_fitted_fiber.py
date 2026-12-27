"""Continuous geometry and guided-mode checks for both fiber circles."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, j1, k0, k1

from OptiFEM import solve_modes
from OptiFEM.fitted_fiber import fitted_fiber_mesh


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1.0])
@pytest.mark.parametrize("order", [1, 2])
def test_radial_deviation(order, scale):
    tolerance = scale * (0.01 if order == 1 else 1e-5)
    fit = fitted_fiber_mesh(core_radius=scale, outer_radius=4 * scale, max_deviation=tolerance, order=order)
    space = fit.space
    assert not fit.core_cells.flags.writeable
    corners = space.points[space.cells[:, :3]]
    assert np.all(np.linalg.det(corners[:, 1:] - corners[:, :1]) > 0)

    # Reconstruct each circle independently by edge ownership. Confirm all
    # edge samples, including the ideal interior extrema at ±1/sqrt(2).
    edges = {}
    for cell, in_core in zip(space.cells, fit.core_cells):
        for i in range(3):
            key = tuple(sorted((cell[i], cell[(i + 1) % 3])))
            edges.setdefault(key, []).append((in_core, cell[i + 3] if order == 2 else None))
    groups = {scale: [], 4 * scale: []}
    for (a, b), owners in edges.items():
        if len(owners) == 1:
            radius = 4 * scale
        elif owners[0][0] != owners[1][0]:
            assert owners[0][1] == owners[1][1]
            radius = scale
        else:
            continue
        groups[radius].append([a, b, owners[0][1]] if order == 2 else [a, b])
    for (radius, segments), bound in zip(groups.items(), (fit.core_error_bound, fit.outer_error_bound)):
        assert len(segments) == 8 * fit.resolution
        values = space.points[segments]
        a, b = values[:, 0], values[:, 1]
        mid = (a + b) / 2 if order == 1 else values[:, 2]
        errors = []
        for t in np.r_[np.linspace(-1, 1, 33), 1 / np.sqrt(2)]:
            p = a * (t * (t - 1) / 2) + b * (t * (t + 1) / 2) + mid * (1 - t**2)
            errors.append(abs(np.linalg.norm(p, axis=1) - radius).max())
        assert 0.99999 * bound <= max(errors) <= bound <= tolerance


@pytest.mark.parametrize("order", [1, 2])
def test_thin_cladding(order):
    fit = fitted_fiber_mesh(core_radius=1, outer_radius=1.001, max_deviation=0.1, order=order)
    assert fit.resolution > 2
    corners = fit.space.points[fit.space.cells[:, :3]]
    assert np.all(np.linalg.det(corners[:, 1:] - corners[:, :1]) > 0)
    assert np.all(fit.space.measures > 0)


def test_budget_before_allocation(monkeypatch):
    setup = dict(core_radius=4.1e-6, outer_radius=32.8e-6, max_deviation=1e-9)
    fit = fitted_fiber_mesh(**setup, max_cells=408)
    assert fit.resolution == 3 and len(fit.space.cells) == 408

    def unexpected(**kwargs):
        pytest.fail("Allocated a mesh beyond the requested budget")

    monkeypatch.setattr("OptiFEM.fitted_fiber.fiber_mesh", unexpected)
    with pytest.raises(ValueError, match="max_cells"):
        fitted_fiber_mesh(**setup, max_cells=407)
    with pytest.raises(ValueError, match="max_cells"):
        fitted_fiber_mesh(**setup, max_cells=1000, order=1)
    with pytest.raises(ValueError, match="indexing limit"):
        fitted_fiber_mesh(**setup, min_resolution=100000, max_cells=10**14)


@pytest.mark.parametrize("bad", [dict(core_radius=4), dict(outer_radius=np.inf), dict(max_deviation=0), dict(max_deviation=np.nan), dict(max_deviation=1e-20), dict(order=True), dict(min_resolution=1), dict(max_cells=1.5)])
def test_bad_input(bad):
    with pytest.raises(ValueError):
        fitted_fiber_mesh(**(dict(core_radius=1, outer_radius=4, max_deviation=0.001) | bad))


def test_lp01_geometry_and_field_convergence():
    radius, wavelength = 4.1e-6, 1.55e-6
    clad = 1.444023621703261
    core = np.hypot(clad, 0.14)
    v = 2 * np.pi * radius * 0.14 / wavelength

    def characteristic(u):
        w = np.sqrt(v**2 - u**2)
        return u * j1(u) / j0(u) - w * k1(w) / k0(w)

    root = brentq(characteristic, 0, v - 1e-10)
    reference = np.sqrt(core**2 - (wavelength * root / (2 * np.pi * radius)) ** 2)
    errors = []
    for minimum in (3, 6, 12):
        fit = fitted_fiber_mesh(core_radius=radius, outer_radius=8 * radius, max_deviation=1e-9, min_resolution=minimum)
        indices, _ = solve_modes(space=fit.space, wavelength=wavelength, refractive_index=np.where(fit.core_cells, core, clad), count=1)
        errors.append((fit.core_error_bound, fit.outer_error_bound, abs(indices[0] - reference)))
    errors = np.array(errors)
    assert np.all(errors[1:, :2] < errors[:-1, :2] / 15)
    assert np.all(errors[1:, 2] < errors[:-1, 2] / 5)
    assert errors[-1, 2] < 1e-8
