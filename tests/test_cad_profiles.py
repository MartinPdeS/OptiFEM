"""Profile resolution, rim grading, and stationary point correction."""

import numpy as np
import pytest
from OptiFEM import CAD
from OptiFEM.cad_projection import distance_query
from OptiFEM.cad_verification import checked_cad_mesh, fit_imported_cad, _size_fields

pytest.importorskip("gmsh")


def test_opposite_meridian(monkeypatch):
    with CAD(unit=1e-3) as c:
        v = c.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
        c.occ.synchronize()
        m = c.model
        face = next(f for _, f in m.getBoundary([(3, v)], oriented=False) if m.getType(2, f) == "Cylinder")
        monkeypatch.setattr(m, "getType", lambda *a: "Surface of Revolution")
        monkeypatch.setattr(m, "getClosestPoint", lambda d, f, x: ((x.reshape(-1, 3) * [-1, -1, 1]).ravel(), None))
        query = distance_query(m, face)
        angles = np.linspace(0, 2 * np.pi, 550)
        p = np.column_stack([np.cos(angles), np.sin(angles), np.full(angles.shape, 0.5)])
        p[:275, :2] *= 1.1
        d = query(p)
        assert np.min(d[:275]) >= 0.1 - 1e-12
        assert np.max(d[:275]) < 0.10001
        assert np.max(d[275:]) < 0.0002


def test_rim_scale():
    with CAD(unit=0.001) as c:
        a = c.occ.addBox(0, 0, 0, 2, 2, 1)
        b = c.occ.addBox(0.02, 0.02, -1, 1.96, 1.96, 3)
        tag = c.occ.cut([(3, a)], [(3, b)])[0][0][1]
        c.occ.synchronize()
        fields = _size_fields(c, [tag], 0.001, None, [], rim_ratio=12)
        assert len(fields) == 2
        for f in fields:
            assert c.model.mesh.field.getNumber(f, "SizeMin") == pytest.approx(0.24)
        assert not _size_fields(c, [tag], 0.0001, None, [], rim_ratio=12)


def test_profile_and_strict_file(tmp_path):
    p = tmp_path / "block.step"
    with CAD(unit=0.001) as c:
        a = c.occ.addCone(0, 0, 0, 0, 0, 1, 1, 0.75)
        c.occ.synchronize()
        fields = _size_fields(c, [a], 0.001, None, [], profile=3)
        assert len(fields) == 1
        assert c.model.mesh.field.getNumber(fields[0], "VIn") == pytest.approx(np.hypot(1, 0.25) * 0.35 / 3)
    with CAD(unit=0.001) as c:
        c.occ.addBox(0, 0, 0, 1, 1, 1)
        c.export_step(path=p)
    fit = fit_imported_cad(path=p, part_names=["a"], spacing=0.0008, profile_intervals=3, rim_ratio=16, strict=True, witness_error_m=1e-9, max_deviation=1e-5)
    assert fit.result.intersections_checked
    assert fit.result.parts["a"].deviation_bound_m <= 1e-5


@pytest.mark.parametrize("options", [dict(rim_ratio=True), dict(profile_intervals=0), dict(rim_ratio=-1)])
def test_bad_resolution(options):
    with CAD(unit=0.001) as c:
        a = c.occ.addBox(0, 0, 0, 1, 1, 1)
        with pytest.raises(ValueError, match="positive integer"):
            checked_cad_mesh(cad=c, regions={"block": [a]}, spacing=0.7, **options)


def test_profile_retry(tmp_path):
    p = tmp_path / "taper.step"
    with CAD(unit=0.001) as c:
        c.occ.addCone(0, 0, 0, 0, 0, 1, 1, 0.75)
        c.export_step(path=p)
    fit = fit_imported_cad(path=p, part_names=["cone"], spacing=0.0008, curvature=6, face_rtol=0.02, volume_rtol=0.02, retry="profile", max_passes=3)
    assert fit.history[0]["cone"].worst_face_area_error > 0.02
    assert fit.spacing_history_m[1] == pytest.approx(0.0008 * 0.24)
    assert fit.result.parts["cone"].worst_face_area_error <= 0.02


def test_local_sizes_follow_final_topology():
    with CAD(unit=0.001) as c:
        a = c.occ.addBox(0, 0, 0, 1, 1, 1)
        b = c.occ.addBox(1, 0, 0, 1, 1, 1)
        calls = []

        def local(tag):
            calls.append(tag)
            x = c.occ.getCenterOfMass(2, tag)[0]
            return 0.2 if abs(x - 1) < 1e-8 else None

        result = checked_cad_mesh(cad=c, regions={"left": [a], "right": [b]}, contacts=[("left", "right")], spacing=0.5, face_size=local)
        assert sorted(calls) == sorted(tag for _, tag in c.model.getEntities(2))
        assert len(calls) == 11
        assert result.contact_areas[("left", "right")] == pytest.approx(1e-6)


@pytest.mark.parametrize("bad", [True, 0, -1, float("nan"), 1])
def test_bad_local_size(bad):
    with CAD(unit=0.001) as c:
        box = c.occ.addBox(0, 0, 0, 1, 1, 1)
        with pytest.raises(ValueError, match="face_size"):
            checked_cad_mesh(cad=c, regions={"part": [box]}, spacing=0.5, face_size=lambda f: bad)
