"""Bessel, material transfer and convergence checks for radial P2 modes."""

from math import pi

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import jv, yv, jvp, yvp

from OptiFEM.materials import Material
from OptiFEM.ring_adaptation import solve_ring_adaptive


def run(**kwargs):
    return solve_ring_adaptive(**(dict(radii=[4.5e-6, 5.5e-6], indices=[2.1], azimuthal_order=40, tolerance_nm=0.01) | kwargs))


def reference(order, lower, upper):
    # Wavenumber in inverse micrometres. Both Dirichlet walls must vanish.
    def determinant(q):
        return jv(order, 4.5 * q) * yv(order, 5.5 * q) - jv(order, 5.5 * q) * yv(order, 4.5 * q)

    q = brentq(determinant, lower, upper)
    return 2 * pi * 2100 / q


@pytest.mark.parametrize("m,radial,lower,upper", [(0, 1, 3.0, 3.3), (40, 1, 8, 9), (40, 2, 10, 11)])
def test_dirichlet_modes(m, radial, lower, upper):
    result = run(azimuthal_order=m, radial_order=radial)
    assert result.converged and result.history[-1].consecutive_passes == 2
    exact = reference(m, lower, upper)
    errors = [abs(h.wavelength_nm - exact) for h in result.history]
    assert errors[-1] < 0.0001
    assert errors[-1] < errors[-2] / 14
    assert result.history[-1].estimate_nm == pytest.approx(errors[-1], rel=0.05)
    assert result.history[0].overlap is None
    assert all(0.99 < h.overlap <= 1 and h.residual < 1e-10 for h in result.history[1:])
    assert len(result.radii) == len(result.field) == result.history[-1].dofs
    assert result.field[0] == result.field[-1] == 0
    assert np.count_nonzero(np.diff(np.signbit(result.field[1:-1]))) == radial - 1


def test_material_interfaces():
    # Propagate (field, radial derivative) through Bessel bases. A zero
    # right-end field independently selects the layered resonance.
    def outer(wavelength_nm):
        state = np.array([0.0, 1.0])
        for a, b, index in [(4.5, 4.8, 1.44), (4.8, 5.2, 2.4), (5.2, 5.5, 1.44)]:
            k = 2 * pi * index / (wavelength_nm * 1e-3)

            def basis(r, k=k):
                return np.array([[jv(40, k * r), yv(40, k * r)], [k * jvp(40, k * r), k * yvp(40, k * r)]])

            state = basis(b) @ np.linalg.solve(basis(a), state)
        return state[0]

    exact = brentq(outer, 1600, 1700)
    result = run(radii=[4.5e-6, 4.8e-6, 5.2e-6, 5.5e-6], indices=[1.44, 2.4, 1.44])
    assert result.converged and abs(result.wavelength_nm - exact) < 0.0001
    assert 4.8e-6 in result.radii and 5.2e-6 in result.radii


def test_dispersion():
    material = Material(index=lambda w: 2.1 - 1e5 * (w - 1.55e-6))
    result = run(indices=[material], bracket_nm=(1450, 1600))
    constant = reference(40, 8, 9)
    exact = brentq(lambda nm: nm - constant * (2.1 - 1e-4 * (nm - 1550)) / 2.1, 1450, 1600)
    assert result.converged and abs(result.wavelength_nm - exact) < 0.0002
    assert all(h.dispersion_defect_nm <= 0.0001 for h in result.history)
    assert run(indices=[material], bracket_nm=(1000, 1200)).status == "solver_failed"
    assert run(indices=[2.1 + 1j], bracket_nm=(1450, 1600)).status == "solver_failed"


def test_guards():
    denied = run(max_dofs=8)
    assert denied.status == "budget_reached" and denied.wavelength_nm is None
    partial = run(max_dofs=33)
    assert partial.status == "budget_reached" and partial.history[-1].dofs == 33
    assert run(max_iterations=3).status == "target_not_reached"
    assert run(minimum_overlap=1).status == "mode_unresolved"
    assert run(minimum_gap=0.5).status == "mode_unresolved"
    assert run(tolerance_nm=1e-15).status == "solver_failed"


@pytest.mark.parametrize("invalid", [dict(indices=[]), dict(radii=[0, 1]), dict(radii=[2, 1]), dict(indices=[-1]), dict(indices=[1j]), dict(azimuthal_order=-1), dict(radial_order=0), dict(radial_order=7), dict(tolerance_nm=0), dict(max_iterations=False), dict(bracket_nm=[1600, 1500])])
def test_bad_inputs(invalid):
    with pytest.raises(ValueError):
        run(**invalid)
