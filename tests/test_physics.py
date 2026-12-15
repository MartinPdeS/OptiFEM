"""Analytical convergence and conservation for both optical problems."""

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import j0, j1, k0, k1
import OptiFEM as fem


def test_slab():
    """Compare with the one-dimensional Robin solution under mesh refinement."""
    diffusion = 1 / 3060
    absorption = 20
    attenuation = np.sqrt(absorption / diffusion)
    thickness = 0.004
    ratio = 0.5 / (diffusion * attenuation)
    denominator = diffusion * attenuation * ((1 + ratio**2) * np.sinh(attenuation * thickness) + 2 * ratio * np.cosh(attenuation * thickness))
    errors = []
    for count in (5, 9):
        space = fem.box_mesh(size=[0.002, 0.002, thickness], shape=(count, count, 2 * count - 1))
        z = space.points[:, 2]
        facets = z[space.boundary_facets]
        top = (facets == 0).all(axis=1)
        leakage = 0.5 * (top | (facets == thickness).all(axis=1))
        fluence = fem.solve_diffusion(
            space=space,
            diffusion=diffusion,
            absorption=absorption,
            leakage=leakage,
            boundary_source=500 * top,
        )
        remaining = attenuation * (thickness - z)
        exact = 500 * (np.cosh(remaining) + ratio * np.sinh(remaining)) / denominator
        errors.append(np.linalg.norm(fluence - exact) / np.linalg.norm(exact))
        balance = space.mass(coefficient=absorption) + space.boundary_mass(coefficient=leakage)
        assert (balance @ fluence).sum() == pytest.approx(0.002, rel=1e-11)
        assert space.boundary_mass().sum() == pytest.approx(4e-5)
    assert errors[1] < errors[0] / 2
    assert errors[1] < 0.002


def test_fiber():
    """Check LP01 against the step-index Bessel equation independently of PyFiberModes."""
    radius = 4.1e-6
    wavelength = 1550e-9
    cladding = 1.444023621703261
    core = np.hypot(cladding, 0.14)
    normalized_frequency = 2 * np.pi * radius * 0.14 / wavelength

    def characteristic(u):
        """Enforce continuity of the scalar field and its radial derivative."""
        w = np.sqrt(normalized_frequency**2 - u**2)
        return u * j1(u) / j0(u) - w * k1(w) / k0(w)

    root = brentq(characteristic, 0, normalized_frequency - 1e-10)
    exact = np.sqrt(core**2 - (wavelength * root / (2 * np.pi * radius)) ** 2)
    errors = []
    for resolution in (6, 12):
        space = fem.fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=resolution)
        radii = np.linalg.norm(space.points, axis=1)
        index = np.where(radii[space.cells].max(axis=1) <= radius * (1 + 1e-12), core, cladding)
        indices, fields = fem.solve_modes(space=space, wavelength=wavelength, refractive_index=index, count=2)
        assert core > indices[0] > cladding > indices[1]
        errors.append(abs(indices[0] - exact))
        np.testing.assert_allclose(fields.T @ space.mass() @ fields, np.eye(2), atol=1e-10)
        assert not fields[space.boundary_facets].any()
        operator = space.mass(coefficient=index**2) - (wavelength / (2 * np.pi)) ** 2 * space.stiffness()
        residual = operator @ fields - (space.mass() @ fields) * indices**2
        residual[space.boundary_facets] = 0
        assert np.linalg.norm(residual) < 1e-10 * np.linalg.norm(operator @ fields)
    assert errors[1] < errors[0] / 2
    assert errors[1] < 1e-5


def test_invalid_problems():
    """Reject singular diffusion and empty eigensystems."""
    space = fem.box_mesh(size=[1, 1, 1], shape=(2, 2, 2))
    with pytest.raises(ValueError, match="Neumann"):
        fem.solve_diffusion(space=space, diffusion=1, absorption=0, leakage=0, boundary_source=0)
    with pytest.raises(ValueError):
        fem.solve_modes(space=space, wavelength=1, refractive_index=1)
    triangle = fem.FunctionSpace(points=np.eye(3, 2), cells=[[0, 1, 2]])
    with pytest.raises(ValueError, match="count"):
        fem.solve_modes(space=triangle, wavelength=1, refractive_index=1)


def test_step_index_equal_node_budget():
    """Compare linear and curved bases on the same number of nodal unknowns."""
    radius = 4.1e-6
    reference = 1.447490504877299  # PyFiberModes SMF-28 LP01 at 1550 nm
    errors = []
    sizes = []
    for order, resolution in [(1, 16), (2, 8)]:
        mesh = fem.fiber_mesh(
            core_radius=radius,
            outer_radius=8 * radius,
            resolution=resolution,
            order=order,
        )
        radii = np.linalg.norm(mesh.points, axis=1)
        core = radii[mesh.cells[:, :3]].max(axis=1) <= radius * (1 + 1e-12)
        indices, _ = fem.solve_modes(
            space=mesh,
            wavelength=1550e-9,
            refractive_index=np.where(core, 1.450794341054928, 1.444023621703261),
        )
        errors.append(abs(indices[0] - reference))
        sizes.append(len(mesh.points))
    assert sizes[0] == sizes[1]
    assert errors[1] < 5e-8
    assert errors[1] < errors[0] / 80
