"""Optical continuation and independent checks of mesh corrections."""

from dataclasses import replace
import numpy as np
import pytest
import OptiFEM as fem


def test_recycle_and_rollback():
    """Follow TE10, retain the accepted sample and reset seeds on remeshing."""
    guide = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=10)
    tracker = fem.ModeTracker()
    settings = dict(section=guide.mesh(), order=2, target_index=0.92)
    first = tracker.solve(wavelength=1.5e-6, **settings)
    second = tracker.solve(wavelength=1.52e-6, **settings)
    assert first.recycled_vectors == 0 and second.recycled_vectors == 1
    assert second.effective_indices[0].real == pytest.approx(np.sqrt(1 - (1.52 / 4) ** 2), abs=1e-5)
    with pytest.raises(fem.ModeSweepError, match="target index") as caught:
        tracker.solve(wavelength=1.65e-6, max_iterations=1, rtol=1e-14, **settings)
    assert caught.value.accepted[0] is tracker.previous is second
    third = tracker.solve(wavelength=1.54e-6, **settings)
    assert third.recycled_vectors == 1
    refined = tracker.solve(section=guide.mesh(resolution=20), order=2, target_index=0.92, wavelength=1.54e-6)
    assert refined.recycled_vectors == 0


def test_wider_degenerate_pool_and_screening():
    """Retain a rotated subspace and screen duplicate, PML and inaccurate modes."""
    space = fem.rectangle_mesh(size=(1, 1), shape=(2, 1))
    fields = np.broadcast_to(np.eye(3), (4, 3, 3)).copy()
    modes = fem.VectorModes(effective_indices=np.array([1.5, 1.5, 1.4]), electric=fields, magnetic=fields, residuals=np.zeros(3), wavelength=1e-6, space=space)
    pair = modes._transform(order=np.array([0, 1]), scale=np.ones(2))
    rotated = fields @ np.array([[0, 0.6, 0.8], [0, -0.8, 0.6], [1, 0, 0]])
    pool = replace(modes, electric=rotated, magnetic=rotated, effective_indices=np.array([1.4, 1.5, 1.5]))
    matched = fem.track_modes(results=[pair, pool], minimum_overlap=0.999)[-1]
    np.testing.assert_allclose(matched.tracking_confidence, [1, 1])
    np.testing.assert_allclose(matched.effective_indices, [1.5, 1.5])
    bad = fields.copy()
    bad[:, :, 1] = -bad[:, :, 0]
    bad[0, :, 2] = 0
    suspect = replace(modes, electric=bad, physical_cells=np.array([True, False, False, False]))
    np.testing.assert_array_equal(suspect.resolved_modes(), [True, False, False])
    np.testing.assert_array_equal(replace(modes, residuals=np.array([1, 0, np.nan])).resolved_modes(), [False, True, False])


def test_resonance_and_interrupted_scan():
    """Detect complex-index curvature that is invisible to field overlaps."""
    section = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=8).mesh()
    base = section.solve(wavelength=1.5e-6, target_index=0.92)

    def solve(*, wavelength):
        """One Lorentz pole with constant spatial profile."""
        if wavelength > 1.6e-6:
            raise RuntimeError("interrupted")
        offset = (wavelength - 1.5e-6) / 1e-8
        return replace(base, wavelength=wavelength, effective_indices=np.array([1.45 - 0.01 / (offset + 1j)]))

    results = fem.adaptive_mode_sweep(solve=solve, wavelengths=[1.4e-6, 1.6e-6], index_tolerance=0.001)
    assert len(results) > 4
    assert max(mode.effective_indices.imag[0] for mode in results) == pytest.approx(0.01)
    with pytest.raises(fem.ModeSweepError) as caught:
        fem.adaptive_mode_sweep(solve=solve, wavelengths=[1.4e-6, 1.5e-6, 1.7e-6])
    assert len(caught.value.accepted) == 2


def test_index_and_splitting_error():
    """Recover manufactured quadratic corrections for a nondegenerate pair."""
    section = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=8).mesh()
    base = section.solve(wavelength=1.5e-6, target_index=0.85, count=2)
    h = np.array([1.0, 0.5, 0.25, 0.125])
    modes = [replace(base, effective_indices=np.array([1.51, 1.50]) + step**2 * np.array([0.002, 0.001])) for step in h]
    report = fem.estimate_mode_errors(results=modes, spacings=h * 1e-6)
    assert report["indices"][0]["limit"] == pytest.approx(1.51)
    assert report["splitting"]["correction"] == pytest.approx(0.001 * h[-1] ** 2)


def test_intermediate_steps(monkeypatch):
    """A 60-degree polarization change needs four 15-degree steps at 95%."""
    section = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=8).mesh()

    def rotate(self, *, wavelength, _recycle, **options):
        """Use a known unit field that rotates continuously with wavelength."""
        angle = (wavelength - 1.5e-6) / 1e-7 * np.pi / 3
        field = np.zeros((len(self.space.cells), 3, 1), complex)
        field[:, 0, 0], field[:, 1, 0] = np.cos(angle), np.sin(angle)
        _recycle[:] = [np.ones((2, 1))]
        return fem.VectorModes(effective_indices=np.array([1.5]), electric=field, magnetic=field, residuals=np.zeros(1), wavelength=wavelength, space=self.space)

    monkeypatch.setattr(fem.MaxwellSolver, "solve", rotate)
    tracker = fem.ModeTracker()
    settings = dict(section=section, target_index=1.5, candidate_limit=1)
    first = tracker.solve(wavelength=1.5e-6, **settings)
    with pytest.raises(fem.ModeSweepError, match="overlap"):
        tracker.solve(wavelength=1.6e-6, max_depth=1, **settings)
    assert tracker.previous is first
    last = tracker.solve(wavelength=1.6e-6, max_depth=2, **settings)
    assert tracker.inserted == 3
    assert last.tracking_confidence[0] == pytest.approx(np.cos(np.pi / 12))
    assert last.wavelength == 1.6e-6
