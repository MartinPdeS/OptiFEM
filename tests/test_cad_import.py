"""Real OpenCASCADE file exchange, rejection and preservation checks."""

import math

import pytest

from OptiFEM import CAD
from OptiFEM.cad_import import checked_import

gmsh = pytest.importorskip("gmsh")


def write(path, build):
    with CAD(unit=1e-3) as cad:
        build(cad.occ)
        cad.occ.synchronize()
        cad.gmsh.write(str(path))


@pytest.mark.parametrize("suffix", [".step", ".stp", ".brep"])
def test_solid_round_trip(tmp_path, suffix):
    path = tmp_path / ("part" + suffix)
    write(path, lambda occ: occ.addBox(0, 0, 0, 1, 2, 3))
    original = path.read_bytes()
    with checked_import(path=path, heal_tolerance=1e-10) as model:
        assert len(model.tags) == 1
        for snapshot in (model.before, model.after):
            (part,) = snapshot
            assert part["volume_m3"] == pytest.approx(6e-9, abs=1e-18)
            assert part["center_m"] == pytest.approx((0.0005, 0.001, 0.0015))
            assert sum(face["area_m2"] for face in part["faces"]) == pytest.approx(22e-6)
            assert len(part["edge_lengths_m"]) == 12
        mesh = model.cad.mesh(regions={"body": list(model.tags)}, spacing=0.5)
    assert mesh.measures.sum() == pytest.approx(6e-9, abs=1e-18)
    assert path.read_bytes() == original
    assert not gmsh.isInitialized()


def test_brep_poles_and_scale(tmp_path):
    path = tmp_path / "sphere.brep"
    write(path, lambda occ: occ.addSphere(0, 0, 0, 2))
    with checked_import(path=path, unit=1e-6) as model:
        assert model.after[0]["volume_m3"] == pytest.approx(4 * math.pi * (2e-6) ** 3 / 3, abs=1e-28)
        assert model.heal_tolerance is None


@pytest.mark.parametrize("offset", [0.5, 1.0, 2.0])
def test_contact_and_overlap(tmp_path, offset):
    path = tmp_path / "pair.step"

    def assembly(occ):
        occ.addBox(0, 0, 0, 1, 1, 1)
        occ.addBox(offset, 0, 0, 1, 1, 1)

    write(path, assembly)
    if offset < 1:
        with pytest.raises(ValueError, match="overlap"), checked_import(path=path):
            pytest.fail("Overlapping parts exposed to the caller")
    else:
        with checked_import(path=path) as model:
            assert len(model.tags) == 2


@pytest.mark.parametrize("with_solid", [False, True])
def test_reject_loose_surfaces(tmp_path, with_solid):
    path = tmp_path / "open.brep"

    def loose_sheet(occ):
        occ.addRectangle(2, 0, 0, 1, 1)
        if with_solid:
            occ.addBox(0, 0, 0, 1, 1, 1)

    write(path, loose_sheet)
    with pytest.raises(ValueError, match="Unattached geometry|No solid"), checked_import(path=path):
        pytest.fail("Open surface accepted")
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("suffix", [".step", ".brep"])
def test_damaged_file(tmp_path, suffix):
    path = tmp_path / ("bad" + suffix)
    path.write_text("invalid geometry")
    with pytest.raises(ValueError, match="Rejected"), checked_import(path=path):
        pytest.fail("Corrupt geometry accepted")
    assert not gmsh.isInitialized()


def test_refuse_changed_geometry(tmp_path, monkeypatch):
    path = tmp_path / "small.brep"
    write(path, lambda occ: occ.addBox(0, 0, 0, 1, 2, 3))
    with pytest.raises(ValueError, match="edge length"), checked_import(path=path, heal_tolerance=1e-3):
        pytest.fail("Excessive healing tolerance accepted")

    # Force a real OCC mutation preserving total volume but moving faces.
    def translate(*args, **kwargs):
        gmsh.model.occ.translate(gmsh.model.occ.getEntities(3), 0.1, 0, 0)

    monkeypatch.setattr(gmsh.model.occ, "healShapes", translate)
    with pytest.raises(ValueError, match="Healing changed"), checked_import(path=path, heal_tolerance=1e-9):
        pytest.fail("Translated solid accepted")
    assert not gmsh.isInitialized()


def test_context_ownership_and_inputs(tmp_path):
    path = tmp_path / "part.step"
    write(path, lambda occ: occ.addBox(0, 0, 0, 1, 1, 1))
    for settings in (dict(unit=1), dict(heal_tolerance=-1), dict(rtol=math.nan)):
        with pytest.raises(ValueError), checked_import(path=path, **settings):
            pytest.fail("Bad controls accepted")
    with CAD() as caller:
        tag = caller.occ.addBox(0, 0, 0, 2, 2, 2)
        with pytest.raises(RuntimeError, match="already active"), checked_import(path=path):
            pytest.fail("Live session replaced")
        assert caller.occ.getMass(3, tag) == pytest.approx(8)
    with pytest.raises(RuntimeError, match="caller"), checked_import(path=path):
        raise RuntimeError("caller failure")
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("factor,split,accept", [(128, False, True), (512, False, False), (128, True, False)])
def test_rounded_pole(tmp_path, monkeypatch, factor, split, accept):
    """Emulate STEP decimal rounding on actual OCC sphere topology."""
    path = tmp_path / "rounded.brep"
    write(path, lambda occ: occ.addSphere(0, 0, 0, 1))
    original = gmsh.model.occ.getMass
    adjacent = gmsh.model.getAdjacencies

    def mass(dim, tag):
        if dim == 1 and gmsh.model.getType(dim, tag) == "Unknown":
            return factor * math.ulp(1.0) * math.sqrt(12)
        return original(dim, tag)

    def adjacency(dim, tag):
        faces, ends = adjacent(dim, tag)
        if split and dim == 1 and gmsh.model.getType(dim, tag) == "Unknown":
            ends[1] += 1
        return faces, ends

    monkeypatch.setattr(gmsh.model.occ, "getMass", mass)
    monkeypatch.setattr(gmsh.model, "getAdjacencies", adjacency)
    if accept:
        with checked_import(path=path, unit=1e-3) as model:
            assert len(model.after[0]["pole_edges"]) == 2
    else:
        with pytest.raises(ValueError, match="incidence 1"), checked_import(path=path, unit=1e-3):
            pytest.fail("Ambiguous pole accepted")


def test_spline_pole_follows_specific_trim():
    from OptiFEM.cad_import import _collapsed_edge

    with CAD(unit=0.001) as cad:
        occ = cad.occ
        tip = occ.addPoint(0, 0, 0)
        far = occ.addPoint(0, 1, 0)
        face = occ.addBSplineSurface([tip, tip, far, occ.addPoint(1, 1, 0)], 2, degreeU=1, degreeV=1)
        occ.synchronize()
        found = []
        for _, edge in cad.model.getEntities(1):
            if _collapsed_edge(cad.model, edge, face, tip, 1e-12):
                found.append(edge)
                assert not _collapsed_edge(cad.model, edge, face, far, 1e-12)
        assert len(found) == 1
        assert occ.getMass(1, found[0]) == pytest.approx(0, abs=1e-14)
