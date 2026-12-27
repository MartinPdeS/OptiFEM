"""Integration guards for contact probes, local projection and curved Tet10."""

import numpy as np
import pytest
from OptiFEM import CAD
from OptiFEM.cad_contacts import classify_contacts
from OptiFEM.cad_curved import checked_curved_mesh
from OptiFEM.cad_import import checked_import
from OptiFEM.cad_projection import distance_query
from OptiFEM.cad_verification import checked_cad_mesh, fit_imported_cad, GenerationFailure

gmsh = pytest.importorskip("gmsh")


@pytest.mark.parametrize("origin,kind", [((1, 0.5, 0), "face"), ((1, 1, 1), "point"), ((1, 1, 0), "edge"), ((1.1, 0, 0), "clearance"), ((1.00001, 0, 0), "near"), ((0.9, 0, 0), "overlap")])
def test_probe(origin, kind):
    with CAD(unit=0.001) as cad:
        a = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        b = cad.occ.addBox(*origin, 1, 1, 1)
        cad.occ.synchronize()
        before = cad.model.getEntities()
        (pair,) = classify_contacts(cad=cad, parts={"a": a, "b": b}, tolerance_m=1e-7)
        assert pair.kind == kind
        assert cad.model.getEntities() == before
        if kind == "face":
            assert pair.area_m2 == pytest.approx(0.5e-6)
        if kind == "overlap":
            assert pair.overlap_m3 == pytest.approx(1e-10, abs=1e-18)


@pytest.mark.parametrize("gap", [0, 1e-5])
def test_scoped_boolean(gap):
    with CAD(unit=0.001) as cad:
        a = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        b = cad.occ.addBox(1 + gap, 0, 0, 1, 1, 1)
        key = "Geometry.ToleranceBoolean"
        old = gmsh.option.getNumber(key)
        opts = dict(cad=cad, regions={"a": [a], "b": [b]}, spacing=0.45, contacts=[("a", "b")], boolean_tolerance_m=5e-9)
        if gap:
            with pytest.raises(ValueError, match="clearance"):
                checked_cad_mesh(**opts)
        else:
            assert checked_cad_mesh(**opts).contact_areas[("a", "b")] == pytest.approx(1e-6)
        assert gmsh.option.getNumber(key) == old


def test_sphere_backside(monkeypatch):
    with CAD(unit=0.001) as c:
        c.occ.addSphere(3, 4, 5, 10)
        c.occ.synchronize()
        face = c.model.getEntities(2)[0][1]
        monkeypatch.setattr(c.model, "getClosestPoint", lambda *a: pytest.fail("general projection"))
        offsets = np.array([[0, 0, -9.9], [0, 9.0, 0], [10, 0, 0], [0, 0, 0]])
        np.testing.assert_allclose(distance_query(c.model, face)(offsets + [3, 4, 5]), [0.1, 1, 0, 10], atol=1e-12)


def test_torus_wrap(tmp_path, monkeypatch):
    path = tmp_path / "ring.brep"
    with CAD(unit=0.001) as cad:
        cad.occ.addTorus(0, 0, 0, 2, 1)
        cad.occ.synchronize()
        cad.gmsh.write(str(path))
    with checked_import(path=path) as c:
        assert len(c.tags) == 1
    original = gmsh.model.getParametrizationBounds

    def wrapped(d, t):
        lo, hi = original(d, t)
        return lo, hi + [0, 1e-5] if d == 2 else hi

    monkeypatch.setattr(gmsh.model, "getParametrizationBounds", wrapped)
    with pytest.raises(ValueError, match="toroidal"), checked_import(path=path):
        pytest.fail("overlapping seam admitted")


def test_curved_cylinder():
    with CAD(unit=0.001) as c:
        v = c.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
        out = checked_curved_mesh(cad=c, regions={"base": [v]}, spacing=0.45, curvature=20, volume_rtol=0.03, face_rtol=0.03, max_deviation=2e-5)
        assert out.min_jacobian_m3 > 0 and out.space.order == 2
        assert out.volume_errors["base"] < out.linear.parts["base"].relative_error / 100
        assert max(out.deviations_m.values()) < 1e-7
        assert max(out.area_errors.values()) < 1e-4


@pytest.mark.parametrize("attempts", [1, 2])
def test_reopen_after_failure(monkeypatch, tmp_path, attempts):
    path = tmp_path / "box.step"
    with CAD(unit=0.001) as cad:
        cad.occ.addBox(0, 0, 0, 1, 1, 1)
        cad.export_step(path=path)
    generate = gmsh.model.mesh.generate
    calls = []

    def transient(d):
        calls.append(d)
        if len(calls) == 1:
            raise Exception("injected generator error")
        return generate(d)

    monkeypatch.setattr(gmsh.model.mesh, "generate", transient)
    opts = dict(path=path, spacing=0.0004, part_names=["a"], recover_generation=True, max_passes=attempts)
    if attempts == 1:
        with pytest.raises(GenerationFailure, match="Exhausted"):
            fit_imported_cad(**opts)
    else:
        fit = fit_imported_cad(**opts)
        assert fit.generation_failures[0][:2] == (1, 0.0004)
        assert fit.curvature_history == (16, 20)
        assert fit.result.parts["a"].relative_error < 1e-10
    assert len(calls) == attempts


def test_torus_distance():
    with CAD(unit=0.001) as c:
        c.occ.addTorus(3, 4, 5, 8, 2, zAxis=[1, 0, 0])
        c.occ.synchronize()
        tag = c.model.getEntities(2)[0][1]
        points = np.array([[0, 10, 0], [1, 8, 0], [0, 6, 0], [0, 0, 0]]) + [3, 4, 5]
        np.testing.assert_allclose(distance_query(c.model, tag)(points), [0, 1, 0, 6], atol=1e-12)


def test_controlled_optimization():
    with CAD(unit=0.001) as c:
        parts = {n: [c.occ.addBox(i, 0, 0, 1, 1, 1)] for i, n in enumerate(("a", "b"))}
        result = checked_cad_mesh(cad=c, regions=parts, spacing=0.32, contacts=[("a", "b")], optimize_passes=2)
        assert result.contact_areas[("a", "b")] == pytest.approx(1e-6)
        assert max(p.relative_error for p in result.parts.values()) < 1e-10
        assert sum(p.tetrahedra for p in result.parts.values()) == len(result.space.cells)


def test_reject_uncertified_cell(monkeypatch):
    from OptiFEM.core.tetrahedra import TetrahedralMesh

    original = TetrahedralMesh.jacobian_bounds

    def uncertain(self):
        bounds = original(self)
        bounds[0, 0] = 0
        return bounds

    monkeypatch.setattr(TetrahedralMesh, "jacobian_bounds", uncertain)
    with CAD(unit=0.001) as c:
        tag = c.occ.addBox(0, 0, 0, 1, 1, 1)
        with pytest.raises(ValueError, match="Uncertified curved"):
            checked_curved_mesh(cad=c, regions={"body": [tag]}, spacing=0.45)


def test_bspline_local_projection():
    from OptiFEM.cad_projection import spline_distances, surface_parameters

    with CAD(unit=0.001) as c:
        occ = c.occ
        ids = [occ.addPoint(i, j, 0.07 * (i * i + j * j)) for j in range(4) for i in range(4)]
        face = occ.addBSplineSurface(ids, 4)
        occ.synchronize()
        c.model.mesh.generate(2)
        data = surface_parameters(c.model, face)
        cells = c.model.mesh.getElements(2, face)[2][0].reshape(-1, 3)
        edges = cells[:, :2]
        tags, xyz, _ = c.model.mesh.getNodes()
        coords = xyz.reshape(-1, 3)[np.argsort(tags)]
        points = np.vstack([coords[np.searchsorted(np.sort(tags), g)].mean(axis=1) for g in (cells, edges)])
        fallback = distance_query(c.model, face)
        result = spline_distances(c.model, face, data, cells, edges, points, fallback)
        np.testing.assert_allclose(result, fallback(points), atol=1e-7)
        assert np.all(result > 0)


def test_balanced_recovery(tmp_path):
    path = tmp_path / "ball.step"
    with CAD(unit=0.001) as c:
        c.occ.addSphere(0, 0, 0, 1)
        c.export_step(path=path)
    result = fit_imported_cad(path=path, part_names=["ball"], spacing=0.0008, curvature=12, volume_rtol=0.04, face_rtol=0.12, retry="balanced", max_passes=4)
    assert result.spacing_history_m[1] < result.spacing_history_m[0]
    assert result.curvature_history[:2] == (12, 12)
    assert result.result.parts["ball"].relative_error <= 0.04


def test_reversed_native_elements(monkeypatch):
    with CAD(unit=0.001) as c:
        tag = c.occ.addBox(0, 0, 0, 1, 1, 1)
        generate = c.generate

        def reverse(**kwargs):
            generate(**kwargs)
            c.model.mesh.reverse([(3, tag)])

        monkeypatch.setattr(c, "generate", reverse)
        with pytest.raises(ValueError, match="Negative orientation"):
            checked_cad_mesh(cad=c, regions={"body": [tag]}, spacing=0.45)


def test_quadratic_bond():
    with CAD(unit=0.001) as c:
        regions = {name: [c.occ.addBox(i, 0, 0, 1, 1, 1)] for i, name in enumerate(["first", "second"])}
        fit = checked_curved_mesh(cad=c, regions=regions, spacing=0.4, contacts=[("first", "second")])
        assert len(fit.area_errors) == 11
        assert max(fit.volume_errors.values()) < 1e-10
        assert fit.linear.contact_areas[("first", "second")] == pytest.approx(1e-6)
