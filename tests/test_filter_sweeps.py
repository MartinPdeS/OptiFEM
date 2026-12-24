"""Validate port projection and single-mode ring response."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.core.tetrahedra import TetrahedralMesh
from OptiFEM.laboratory import run_experiment


@pytest.mark.parametrize("method", ["matrix_free", "fgmres", "iterative"])
def test_budgeted_sweep(method):
    """Match a direct solve with two concurrent wavelengths and no field arrays."""
    mesh = fem.box_mesh(size=(0.3, 0.2, 0.6), shape=(3, 3, 6))
    inputs = dict(mesh=mesh, wavelengths=[1.55, 0.55], permittivity=1 + 0.01j)
    reference = fem.sweep_maxwell_3d(**inputs, solver="direct")
    options = dict(**inputs, solver=method, ports_only=True, jobs=2)
    result = fem.sweep_maxwell_3d(**options, krylov_bytes=800000)
    assert not result[0].warnings and "Higher modes" in result[1].warnings[0]
    for full, light in zip(reference, result):
        assert light.electric is None and light.magnetic is None
        assert light.port_power <= 1.00001
        np.testing.assert_allclose([full.s11, full.s21], [light.s11, light.s21], atol=2e-7)
    with pytest.raises(ValueError, match="budget"):
        fem.sweep_maxwell_3d(**options, krylov_bytes=10)
    with pytest.raises(ValueError, match="field arrays"):
        fem.sweep_maxwell_3d(**options, field_directory="invalid")


def test_ring_outputs():
    """Equal coupling and negligible loss give complete resonant transfer."""
    radius = 10e-6
    ring = fem.Microring(radius=radius, index=100 * 1.55e-6 / (2 * np.pi * radius), loss=1e-9)
    power = ring.coupling * np.exp(-ring.gap / ring.decay)
    delays = np.arange(-2, 3) / (2 * np.pi * radius * ring.group)
    wavelengths = 1 / (1 / ring.reference + delays)
    through, drop = ring.add_drop(wavelengths=wavelengths, drop_coupling=power)
    np.testing.assert_allclose(abs(drop), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(abs(through), 0, atol=1e-10)
    np.testing.assert_allclose(ring.free_spectral_range, ring.reference**2 * delays[3], rtol=1e-13, atol=0)
    with pytest.raises(ValueError):
        ring.add_drop(wavelengths=wavelengths, drop_coupling=1.1)


def test_filter_data():
    """Export the same peak as the spectral scan and conserve power."""
    report = run_experiment(study="add_drop")
    data = report["spectrum"]
    assert max(data["drop_percent"]) == pytest.approx(report["metrics"]["Peak drop (%)"])
    total = np.array(data["drop_percent"]) + data["through_percent"]
    assert np.all(total <= 100)
    assert np.all(total > 0)


def test_verified_fixture():
    """Uniform TEM transmission has a known phase and no reflection."""
    settings = dict(size=(0.2, 0.18, 0.5), shapes=[(3, 3, 6), (4, 4, 9), (5, 5, 12), (6, 6, 14)])
    scan = fem.verify_ports(**settings, wavelengths=[1.5, 1.6], tolerance=0.03)
    assert scan["passed"] and len(scan["history"]) == 3
    for wavelength, result in zip([1.5, 1.6], scan["results"]):
        assert abs(result.s21 - np.exp(1j * np.pi / wavelength)) < 0.01
        assert abs(result.s11) < 0.01
    strict = fem.verify_ports(**settings, wavelengths=[1.5], tolerance=1e-10)
    assert not strict["passed"] and len(strict["history"]) == 4
    with pytest.raises(ValueError, match="increasing"):
        fem.verify_ports(size=settings["size"], shapes=[(3, 3, 4)] * 3, wavelengths=[1.5])


def test_import_check():
    """Reject duplicate connectivity before creating native matrices."""
    mesh = TetrahedralMesh(points=np.eye(4, 3), cells=[[0, 1, 2, 3]])
    space = fem.from_tetrahedra(mesh=mesh, check_topology=True)
    assert space.measures.sum() == pytest.approx(1 / 6)
    repeated = TetrahedralMesh(points=mesh.points, cells=[[0, 1, 2, 3], [2, 1, 0, 3]])
    with pytest.raises(ValueError, match="Inconsistent tetrahedral connectivity"):
        fem.from_tetrahedra(mesh=repeated, check_topology=True)


def test_port_cutoff_warning():
    """Power alone cannot certify a model above higher-mode cutoff."""
    report = fem.verify_ports(size=(0.3, 0.2, 0.3), wavelengths=[0.55], shapes=[(3, 3, 6), (4, 4, 9), (5, 5, 12)], tolerance=0.5)
    assert not report["passed"] and report["warnings"]
    assert report["history"][-1]["change"] < 0.5
