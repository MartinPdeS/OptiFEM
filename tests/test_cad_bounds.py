"""One-sided bounds on trimmed faces, including points between CAD samples."""

import math

import numpy as np
import pytest

from OptiFEM import CAD
from OptiFEM import cad_bounds
from OptiFEM.cad_bounds import bound_face_distance
from OptiFEM.cad_verification import FitRejected, checked_cad_mesh

pytest.importorskip("gmsh")


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1])
def test_box_forces_global_checks(monkeypatch, unit):
    from OptiFEM import mesh_checks

    checks = []
    original = mesh_checks._unresolved_pairs

    def trace(*args, **kwargs):
        checks.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(mesh_checks, "_unresolved_pairs", trace)
    with CAD(unit=unit) as cad:
        a = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        b = cad.occ.addBox(1, 0, 0, 1, 1, 1)
        result = checked_cad_mesh(cad=cad, regions={"a": [a], "b": [b]}, contacts=[("a", "b")], spacing=0.7, strict=True, max_deviation=unit * 1e-6, witness_error_m=unit * 1e-9, intersections=False, optimize_passes=1)
    assert len(checks) >= 2  # initial mesh and constrained optimization
    assert result.intersections_checked
    assert result.contact_areas[("a", "b")] == pytest.approx(unit**2, abs=0, rel=1e-12)
    for part in result.parts.values():
        assert unit * 1e-9 <= part.deviation_bound_m <= unit * 1e-6


def test_sphere_whole_surface():
    with CAD(unit=1e-3) as cad:
        tag = cad.occ.addSphere(0, 0, 0, 1)
        result = checked_cad_mesh(cad=cad, regions={"ball": [tag]}, spacing=0.7, curvature=10, volume_rtol=0.3, strict=True, max_deviation=1.5e-4, witness_error_m=1e-10)
    detail = result.parts["ball"]
    xyz = result.space.points[result.space.boundary_facets]
    weights = np.array([[i, j, 15 - i - j] for i in range(16) for j in range(16 - i)]) / 15
    values = weights @ xyz
    observed = np.abs(np.linalg.norm(values, axis=2) - 1e-3).max()
    assert 0 < observed <= detail.deviation_bound_m <= 1.5e-4
    assert 0 < detail.sampled_deviation <= detail.deviation_bound_m


def test_planar_annulus_chord():
    # Projecting this triangle to the infinite supporting plane gives zero
    # everywhere, but one edge bridges the drilled hole.
    unit = 1e-3
    with CAD(unit=unit) as cad:
        outer = cad.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
        tool = cad.occ.addCylinder(0, 0, -0.1, 0, 0, 1.2, 0.3)
        cad.occ.cut([(3, outer)], [(3, tool)])
        cad.occ.synchronize()
        top = max(cad.model.getEntities(2), key=lambda face: cad.occ.getCenterOfMass(*face)[2])[1]
        triangle = np.array([[[0.3, 0, 1], [0, 0.3, 1], [0.5, 0.5, 1]]]) * unit
        settings = dict(cad=cad, face=top, triangles_m=triangle, max_deviation=0.1 * unit, witness_error_m=1e-10)
        bound = bound_face_distance(**settings)
        coarse = bound_face_distance(**settings, max_depth=0)
        limited = bound_face_distance(**settings, max_patches=5)
    exact = 0.3 * unit * (1 - 1 / math.sqrt(2))
    assert not bound.convex_plane
    assert exact <= bound.upper_m <= 0.1 * unit
    assert bound.depth > 0 and bound.patches > 5
    assert limited.upper_m > 0.1 * unit and limited.patches <= 5
    assert coarse.upper_m > 0.1 * unit and coarse.depth == 0


def test_concave_polygon_does_not_use_convex_shortcut():
    with CAD(unit=1) as cad:
        whole = cad.occ.addRectangle(0, 0, 0, 2, 2)
        notch = cad.occ.addRectangle(1, 1, 0, 2, 2)
        [(dim, face)], _ = cad.occ.cut([(2, whole)], [(2, notch)])
        cad.occ.synchronize()
        chord = np.array([[[1, 2, 0], [2, 1, 0], [0.5, 0.5, 0]]])
        report = bound_face_distance(cad=cad, face=face, triangles_m=chord, max_deviation=0.55, witness_error_m=1e-7)
        assert not report.convex_plane
        assert 0.5 <= report.upper_m <= 0.55


def test_trim_bound_cannot_be_bypassed_by_zero_deviation(monkeypatch):
    # Every corner is a valid witness on a box face. Deliberately use a
    # very poor one, leaving the measured projection errors at zero.
    def corner(cad, face, points_m):
        _, edge = cad.model.getBoundary([(2, face)], oriented=False)[0]
        _, node = cad.model.getBoundary([(1, edge)], oriented=False)[0]
        point = cad.model.getValue(0, node, []) * cad.unit
        return np.broadcast_to(point, points_m.shape)

    monkeypatch.setattr(cad_bounds, "_witnesses", corner)
    with CAD(unit=1) as cad:
        tag = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        with pytest.raises(FitRejected, match="trimmed face") as caught:
            checked_cad_mesh(cad=cad, regions={"block": [tag]}, spacing=0.7, strict=True, max_deviation=1e-5, witness_error_m=1e-8)
    part = caught.value.history[0]["block"]
    assert part.sampled_deviation == 0 and part.deviation_bound_m >= 1


@pytest.mark.parametrize("options", [dict(strict=True), dict(strict=1), dict(strict=False, witness_error_m=1e-8), dict(strict=True, witness_error_m=-1), dict(strict=True, witness_error_m=1e-4), dict(strict=True, witness_error_m=np.nan)])
def test_invalid_strict_controls(options):
    with pytest.raises(ValueError, match="strict|witness_error_m"):
        checked_cad_mesh(cad=None, regions={}, spacing=1, max_deviation=1e-4, **options)


def test_default_remains_sampled():
    with CAD(unit=1) as cad:
        tag = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        report = checked_cad_mesh(cad=cad, regions={"solid": [tag]}, spacing=0.7, max_deviation=1e-9)
    assert not report.intersections_checked
    assert report.parts["solid"].deviation_bound_m is None


def test_reject_unavailable_projection(monkeypatch):
    with CAD(unit=1) as cad:
        face = cad.occ.addRectangle(0, 0, 0, 1, 1)
        cad.occ.synchronize()
        data = dict(cad=cad, face=face, triangles_m=[[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], witness_error_m=1e-8, max_deviation=1e-5)
        monkeypatch.setattr(cad.model, "getClosestPoint", lambda *a: ([], [np.nan] * 6))
        with pytest.raises(ValueError, match="Invalid surface projection"):
            bound_face_distance(**data)


@pytest.mark.parametrize("extra", [dict(max_depth=25), dict(max_depth=False), dict(max_patches=0), dict(triangles_m=[]), dict(triangles_m=np.full((1, 3, 3), np.nan))])
def test_bad_bounds_inputs(extra):
    options = dict(cad=None, face=1, triangles_m=[[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], witness_error_m=1e-8, max_deviation=1e-5)
    with pytest.raises(ValueError, match="triangle|patch"):
        bound_face_distance(**(options | extra))


def test_outward_norm_arithmetic():
    from fractions import Fraction

    # Exact rational differences challenge both cancellation and subnormal
    # squares. The returned radius must bound each exact binary64 vector.
    a = np.array([[1.0, -2.0, math.pi], [1e-180, 1e-200, 1e-155], [2.0**45, 2.0**43, 1e-12]])
    b = np.array([[-1e-17, 1e-15, -1e-17], [0.0, 0.0, 0.0], [2.0**45 - 0.01, 2.0**43 + 1e-2, 1.3e-13]])
    radius = cad_bounds._length(a - b)
    for left, right, r in zip(a, b, radius, strict=True):
        exact = sum((Fraction(float(x)) - Fraction(float(y))) ** 2 for x, y in zip(left, right, strict=True))
        assert Fraction(float(r)) ** 2 >= exact


def test_thin_rotated_planar_face():
    with CAD(unit=1) as cad:
        face = cad.occ.addRectangle(0, 0, 0, 2, 0.001)
        cad.occ.rotate([(2, face)], 0, 0, 0, 1, 0, 0, math.pi / 2)
        cad.occ.rotate([(2, face)], 0, 0, 0, 0, 0, 1, math.pi / 4)
        cad.occ.synchronize()
        xyz = np.array([cad.model.getValue(0, v, []) for _, v in cad.model.getEntities(0)])
        bound = bound_face_distance(cad=cad, face=face, triangles_m=xyz[None, :3], max_deviation=1e-5, witness_error_m=1e-7)
        assert bound.convex_plane
        assert bound.upper_m < 1e-5
