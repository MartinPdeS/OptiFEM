"""Transactional shell and small-feature repair on real OCC shapes."""

import math

import pytest

from OptiFEM import CAD
from OptiFEM.cad_repair import repair_cad

gmsh = pytest.importorskip("gmsh")


def _write(path, build):
    with CAD(unit=1e-3) as cad:
        build(cad.occ)
        cad.occ.synchronize()
        cad.gmsh.write(str(path))


def _plate(occ, *, shell=False, blind=False, radii=(0.035,)):
    body = occ.addBox(-2, -2, 0, 4, 4, 1)
    tools = [(3, occ.addCylinder(i - 0.4, 0.3, 0.5 if blind else -1, 0, 0, 3, radius)) for i, radius in enumerate(radii)]
    occ.cut([(3, body)], tools)
    if shell:
        occ.remove(occ.getEntities(3), recursive=False)


@pytest.mark.parametrize("suffix", [".brep", ".step"])
def test_sew_and_fill(tmp_path, suffix):
    path = tmp_path / ("shell" + suffix)
    _write(path, lambda occ: _plate(occ, shell=True))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="No solid"), repair_cad(path=path, feature_size=1e-4):
        pytest.fail("Implicit sewing")
    with repair_cad(path=path, feature_size=1e-4, sew_tolerance=1e-9, fill_bores=True, max_volume_fraction=0.001) as report:
        assert not report.before
        assert len(report.source_faces) == len(report.sewn[0]["faces"]) == 7
        assert len(report.after[0]["faces"]) == 6
        (hole,) = report.filled_bores
        assert hole["center_m"] == pytest.approx([-4e-4, 3e-4, 5e-4])
        assert hole["volume_m3"] == pytest.approx(math.pi * 0.035**2 * 1e-9, abs=1e-20)
        assert not report.residual
        assert report.after[0]["volume_m3"] == pytest.approx(16e-9, abs=1e-18)
        mesh = report.cad.mesh(regions={"plate": list(report.tags)}, spacing=0.7)
        assert mesh.measures.sum() == pytest.approx(16e-9, abs=1e-18)
    assert path.read_bytes() == original
    assert not gmsh.isInitialized()


def test_size_and_budget_are_independent(tmp_path):
    path = tmp_path / "plate.step"
    _write(path, lambda occ: _plate(occ, radii=(0.035, 0.12)))
    original = path.read_bytes()
    with repair_cad(path=path, feature_size=1e-4) as report:
        assert len([issue for issue in report.issues if issue["issue"] == "small_bore"]) == 1
        assert report.before == report.after
        assert report.issues == report.residual
        assert not report.filled_bores
    with pytest.raises(ValueError, match="volume fraction"), repair_cad(path=path, feature_size=1e-4, fill_bores=True):
        pytest.fail("Volume budget exceeded")
    with repair_cad(path=path, feature_size=1e-4, fill_bores=True, max_volume_fraction=0.001) as report:
        assert len(report.filled_bores) == 1
        assert report.after[0]["volume_m3"] == pytest.approx((16 - math.pi * 0.12**2) * 1e-9, abs=1e-18)
        assert report.after[0]["name"] == report.before[0]["name"]
    assert path.read_bytes() == original


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1.0])
def test_slivers_are_diagnostics(tmp_path, unit):
    path = tmp_path / "film.brep"
    _write(path, lambda occ: occ.addBox(0, 0, 0, 10, 5, 0.01))
    with repair_cad(path=path, unit=unit, feature_size=unit * 0.02, fill_bores=True) as report:
        assert sum(d["issue"] == "short_edge" for d in report.issues) == 4
        assert sum(d["issue"] == "sliver_face" for d in report.issues) == 4
        assert report.issues == report.residual
        assert report.before == report.after


def test_reject_unsafe_operations(tmp_path):
    path = tmp_path / "pair.brep"

    def build(occ):
        occ.addBox(0, 0, 0, 1, 1, 1)
        occ.addBox(1, 0, 0, 1, 1, 1)

    _write(path, build)
    for settings in (dict(fill_bores=True), dict(fill_bores=1), dict(sew_tolerance=0.01), dict(max_volume_fraction=0.1), dict(unit=False)):
        with pytest.raises(ValueError), repair_cad(path=path, feature_size=1e-4, **settings):
            pytest.fail("Unsafe repair allowed")
    path = tmp_path / "open.brep"
    _write(path, lambda occ: occ.addRectangle(0, 0, 0, 1, 1))
    with pytest.raises(ValueError), repair_cad(path=path, feature_size=1e-4, sew_tolerance=1e-10):
        pytest.fail("Open surface accepted")
    assert not gmsh.isInitialized()


def test_no_blind_pockets(tmp_path):
    path = tmp_path / "blind.brep"
    _write(path, lambda occ: _plate(occ, blind=True))
    with repair_cad(path=path, feature_size=1e-4, fill_bores=True, max_volume_fraction=0.001) as report:
        assert not report.filled_bores
        assert report.before == report.after


def test_unexpected_kernel_change(tmp_path, monkeypatch):
    path = tmp_path / "plate.brep"
    _write(path, _plate)
    original = path.read_bytes()
    defeature = gmsh.model.occ.defeature

    def move(*args, **kwargs):
        out = defeature(*args, **kwargs)
        gmsh.model.occ.translate(out, 0.1, 0, 0)
        return out

    monkeypatch.setattr(gmsh.model.occ, "defeature", move)
    with pytest.raises(ValueError, match="changed"), repair_cad(path=path, feature_size=1e-4, fill_bores=True, max_volume_fraction=0.001):
        pytest.fail("Unrequested translation accepted")
    assert not gmsh.isInitialized()
    assert path.read_bytes() == original


def test_skip_counterbore(tmp_path):
    path = tmp_path / "stepped.brep"

    def build(occ):
        body = occ.addBox(-2, -2, 0, 4, 4, 1)
        through = occ.addCylinder(0, 0, -1, 0, 0, 3, 0.025)
        recess = occ.addCylinder(0, 0, 0.65, 0, 0, 1, 0.04)
        occ.cut([(3, body)], [(3, through), (3, recess)])

    _write(path, build)
    with repair_cad(path=path, feature_size=1e-4, fill_bores=True, max_volume_fraction=0.001) as report:
        assert not report.filled_bores
        assert report.before == report.after


def test_sewing_rejects_moved_faces(tmp_path, monkeypatch):
    path = tmp_path / "loose.step"
    _write(path, lambda occ: _plate(occ, shell=True))
    original = path.read_bytes()
    sew = gmsh.model.occ.healShapes

    def move(*args, **kwargs):
        out = sew(*args, **kwargs)
        gmsh.model.occ.translate(gmsh.model.occ.getEntities(3), 0.01, 0, 0)
        return out

    monkeypatch.setattr(gmsh.model.occ, "healShapes", move)
    with pytest.raises(ValueError, match="changed"), repair_cad(path=path, feature_size=1e-4, sew_tolerance=1e-9):
        pytest.fail("Changed source faces accepted")
    assert path.read_bytes() == original


def test_many_bores_share_the_budget(tmp_path):
    path = tmp_path / "array.brep"
    _write(path, lambda occ: _plate(occ, radii=(0.035, 0.035)))
    with pytest.raises(ValueError, match="volume fraction"), repair_cad(path=path, feature_size=1e-4, fill_bores=True, max_volume_fraction=0.0003):
        pytest.fail("Budget applied to individual holes")
    with repair_cad(path=path, feature_size=1e-4, fill_bores=True, max_volume_fraction=0.0005) as report:
        assert len(report.filled_bores) == 2
        assert report.after[0]["volume_m3"] == pytest.approx(16e-9, abs=1e-18)
        assert not report.residual


def test_preserve_post_between_plates(tmp_path):
    """Two circular rims with the axis inside the solid are a structural post."""
    path = tmp_path / "post.brep"

    def build(occ):
        bottom = occ.addBox(-2, -2, 0, 4, 4, 1)
        top = occ.addBox(-2, -2, 2, 4, 4, 1)
        post = occ.addCylinder(0, 0, 0.9, 0, 0, 1.2, 0.035)
        occ.fuse([(3, post)], [(3, bottom), (3, top)])

    _write(path, build)
    with repair_cad(path=path, feature_size=1e-4, fill_bores=True) as report:
        assert not report.filled_bores
        assert report.before == report.after
        assert len(report.after) == 1


def test_resew_closed_solid(tmp_path):
    path = tmp_path / "closed.brep"
    _write(path, _plate)
    with repair_cad(path=path, feature_size=1e-4, sew_tolerance=1e-9) as report:
        assert len(report.before) == len(report.sewn) == len(report.after) == 1
        assert report.after[0]["volume_m3"] == pytest.approx(report.before[0]["volume_m3"], abs=1e-18)
        assert any(issue["issue"] == "small_bore" for issue in report.residual)


def test_collapse_guard(tmp_path):
    path = tmp_path / "slab.brep"
    _write(path, lambda o: o.addBox(0, 0, 0, 1, 1, 0.005))
    data = path.read_bytes()
    with repair_cad(path=path, feature_size=1e-5, collapse_tolerance=1e-9) as r:
        assert r.before == r.after
        assert not r.collapsed_edges
    with pytest.raises(ValueError, match="too close"), repair_cad(path=path, feature_size=1e-5, collapse_tolerance=6e-6):
        pytest.fail()
    assert path.read_bytes() == data


@pytest.mark.parametrize("opts", [{"collapse_tolerance": -1}, {"collapse_tolerance": 1e-4}, {"collapse_tolerance": True}, {"collapse_tolerance": 1e-9, "fill_bores": True}, {"collapse_tolerance": 1e-9, "sew_tolerance": 1e-9}])
def test_bad_collapse(tmp_path, opts):
    path = tmp_path / "body.step"
    _write(path, lambda o: o.addBox(0, 0, 0, 1, 1, 1))
    with pytest.raises(ValueError, match="collapse"), repair_cad(path=path, feature_size=1e-5, **opts):
        pytest.fail()


def test_preserve_spherical_poles(tmp_path):
    path = tmp_path / "sphere.step"
    with CAD(unit=1e-3) as cad:
        cad.occ.addSphere(0, 0, 0, 2)
        cad.export_step(path=path)
    with repair_cad(path=path, feature_size=1e-5, collapse_tolerance=1e-9) as r:
        assert not r.collapsed_edges
        assert r.before == r.after
