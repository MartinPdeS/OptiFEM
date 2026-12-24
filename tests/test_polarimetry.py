"""Analytical polarization and conservation checks."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.laboratory import run_experiment


def test_polarization():
    """A 45 degree half-wave plate swaps x and y and reverses handedness."""
    jones = fem.retarder(retardance=np.pi, angle=np.pi / 4)
    np.testing.assert_allclose(fem.mueller_matrix(jones=jones), np.diag([1, -1, 1, -1]), atol=1e-14)
    quarter = fem.retarder(retardance=np.pi / 2, angle=0)
    np.testing.assert_allclose(fem.mueller_matrix(jones=quarter) @ [1, 0, 1, 0], [1, 0, 0, 1], atol=1e-14)
    with pytest.raises(ValueError):
        fem.mueller_matrix(jones=np.ones((3, 2)))
    report = run_experiment(study="waveplate", parameters=dict(thickness=1550 / 180))
    assert report["metrics"]["Center conversion (%)"] == pytest.approx(100)
    assert np.all(np.diff(report["values"]) <= 1e-12)


def test_scattered_power():
    """Reconstruct an independently excited beam in the oblique scattering frame."""
    mesh = fem.box_mesh(size=[2e-6] * 3, shape=[7] * 3)
    centers = mesh.points[mesh.cells].mean(1)
    particle = np.max(abs(centers - 1e-6), axis=1) < 1e-6 / 3
    settings = dict(mesh=mesh, wavelength=1.5e-6, pml_depth=2e-6 / 3, permittivity=np.where(particle, (1.2 + 0.02j) ** 2, 1.0), angular_order=6, direction=(1, 1, 1), polarization=(1, -1, 0))
    data = fem.scattering_polarimetry(**settings)
    direct = fem.solve_scattering_3d(**settings, ellipticity=15)
    stokes = np.array([1, np.cos(np.pi / 6), 0, np.sin(np.pi / 6)])
    expected = data["weights"] @ (data["mueller"][:, 0] @ stokes)
    assert expected == pytest.approx(direct.scattering, rel=1e-10, abs=0)
    np.testing.assert_allclose(data["directions"], direct.directions)


def test_verified_cube():
    """Track three refinements and independent absorber, domain and angular checks."""
    settings = dict(size=[400e-9] * 3, spacing=200e-9, wavelength=1.5e-6, pml_depth=400e-9, material=lambda *, points: np.where(np.max(abs(points), axis=1) < 200e-9, (1.15 + 0.02j) ** 2, 1.0), solver="fgmres", levels=3, tolerance=0.15)
    limited = fem.verify_scattering(**settings, max_cells=1500)
    assert limited["reason"] == "cell limit" and not limited["passed"]
    study = fem.verify_scattering(**settings, max_cells=26000)
    assert study["passed"]
    assert [row["check"] for row in study["history"]] == ["mesh"] * 3 + ["quadrature", "PML", "domain"]
    assert study["result"].scattering == study["history"][2]["areas"][0]
    assert study["history"][3]["areas"][0] == pytest.approx(study["result"].scattering, rel=1e-8, abs=0)
    for row in study["history"][-3:]:
        assert max(row["change"]) < 0.01 * row["areas"][2]
