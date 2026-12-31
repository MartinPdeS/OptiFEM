"""Independent barrier transmission, refinement and geometry checks."""

from types import SimpleNamespace
import numpy as np
import pytest
import OptiFEM as fem


def test_cutoff_barrier():
    """Compare TE10 tunneling to a rectangular barrier, including opaque limit."""
    mesh = fem.rectangle_mesh(size=(1e-6, 0.5e-6), shape=(9, 5))
    solver = fem.MaxwellSolver(space=mesh, order=2)
    a, b = [solver.solve(wavelength=1.55e-6, refractive_index=n, target_index=t, rtol=1e-11) for n, t in [(1.5, 1.28), (0.5, 0.59j)]]
    for sections, enabled in (([a, b, a], False), ([b, a], True), ([a, b], True)):
        with pytest.raises(ValueError):
            fem.EMEPlan(sections=sections, evanescent=enabled)
    plan = fem.EMEPlan(sections=[a, b, a], evanescent=True)
    beta = np.sqrt(1.5**2 - 0.775**2)
    alpha = np.sqrt(0.775**2 - 0.5**2)
    for length in (0, 5e-7, 1e-3):
        result = plan.solve(lengths=[0, length, 0])
        expected = 0 if length > 1e-4 else 1 / (1 + ((beta**2 + alpha**2) / (2 * beta * alpha) * np.sinh(2 * np.pi * alpha * length / 1.55e-6)) ** 2)
        np.testing.assert_allclose(result.transmission, [[expected]], atol=2e-6)
        np.testing.assert_allclose(result.power_error, 0, atol=1e-10)
        assert result.mismatch.max() < 1e-7


def test_axial_convergence():
    """Require two refinements and report a failed budget on a step."""
    mesh = fem.rectangle_mesh(size=(1e-6, 0.5e-6), shape=(7, 5))
    a, b = [fem.solve_vector_modes(space=mesh, wavelength=1.55e-6, refractive_index=n, target_index=n - 0.2) for n in (1.5, 2)]
    result, report = fem.adaptive_expansion(section_at=lambda z: a, length=1e-6, max_sections=4)
    assert report["converged"] and report["sections"] == 4
    np.testing.assert_allclose(result.scattering, fem.eigenmode_expansion(sections=[a], lengths=[1e-6]).scattering, atol=1e-10)
    _, report = fem.adaptive_expansion(section_at=lambda z: a if z < 0.3e-6 else b, length=1e-6, max_sections=4)
    assert not report["converged"]


def test_nested_geometry():
    """Check mirrored extent, jacket, hollow area and silica separation."""
    pytest.importorskip("gmsh")
    mesh, glass, core = fem.nested_fiber_mesh(spacing=3e-6)
    assert mesh.order == 2 and not np.any(glass & core)
    np.testing.assert_allclose(mesh.measures.sum(), (79.6e-6) ** 2, rtol=1e-9)
    np.testing.assert_allclose(mesh.measures[core].sum(), np.pi * (27.5e-6) ** 2 / 4, rtol=0.025)
    assert np.all(glass[mesh.points[mesh.cells[:, :3]].mean(1).max(1) > 73.6e-6])
    with pytest.raises(ValueError):
        fem.nested_fiber_mesh(tube_radius=30e-6)


@pytest.mark.parametrize("issue", ["stable", "negative", "noise", "ambiguous", "width"])
def test_leakage_screen(monkeypatch, issue):
    """Do not accept unresolved, ambiguous or boundary-sensitive loss."""
    import OptiFEM.tube_fiber as tube

    monkeypatch.setattr(tube, "nested_fiber_mesh", lambda **kw: (None, np.array([False]), None))

    def solve(**kw):
        loss = {"negative": -1.0, "noise": 1e-10, "width": 2.0 if kw["pml_thickness"] < 5e-6 else 1.0}.get(issue, 1.0)
        return SimpleNamespace(effective_indices=np.array([0.99963 + 1j * loss * 1e-10, 0.999]), residuals=[1e-15, 1e-15], loss_db_per_m=[loss, 2.0], confinement_factor=lambda **kw: np.array([0.99, 0.98 if issue == "ambiguous" else 0.1]))

    monkeypatch.setattr(tube, "solve_vector_modes", solve)
    report = tube.qualify_nested_fiber()
    assert report["passed"] == (issue == "stable")
    assert len(report["runs"]) == 6


def test_whitney_blocks():
    """Compare every local matrix to degree-two quadrature across block boundaries."""
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(9, 9, 7))
    eps = np.array([[2, 0.1, 0], [0.1, 3, 0], [0, 0, 4]]) + 0.2j * np.eye(3)
    J = np.diag([1 + 0.1j, 1, 1])
    v = fem.MaxwellVolume(mesh=mesh, permittivity=eps, jacobian=J)
    xyz = mesh.points[v.cells]
    gradients = np.linalg.inv(np.concatenate((np.ones((*xyz.shape[:2], 1)), xyz), axis=2))[:, 1:].transpose(0, 2, 1)
    a, b = np.triu_indices(4, 1)
    inv = np.linalg.inv(J)
    mass = 0
    for q in np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4:
        basis = q[a, None] * gradients[:, b] - q[b, None] * gradients[:, a]
        mass = mass + basis @ (np.linalg.det(J) * inv @ eps @ inv.T) @ basis.transpose(0, 2, 1) / 4
    weights = mesh.measures[:, None, None] * v.orientation[:, :, None] * v.orientation[:, None, :]
    np.testing.assert_allclose(v.mass, weights * mass, atol=1e-14)
    x = np.arange(v.size) + 1j
    local = (v.stiffness - (2 * np.pi) ** 2 * v.mass) @ x[v.dofs][..., None]
    expected = np.zeros_like(x)
    np.add.at(expected, v.dofs, local[:, :, 0])
    np.testing.assert_allclose(v.apply(values=x, wavelength=1), expected, rtol=1e-11, atol=1e-9)
