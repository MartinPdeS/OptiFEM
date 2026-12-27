"""Regression cases for unintended bonds, component loss and curved shape error."""

import numpy as np
import pytest
from OptiFEM import CAD, CurrentSolver
from OptiFEM.cad_verification import checked_cad_mesh

pytest.importorskip("gmsh")


def pair(origin, contacts=(), unit=1e-3, **options):
    with CAD(unit=unit) as cad:
        left = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        right = cad.occ.addBox(*origin, 1, 1, 1)
        return checked_cad_mesh(cad=cad, regions={"lead": [left], "pad": [right]}, spacing=0.45, contacts=contacts, **options)


@pytest.mark.parametrize(
    "origin,message",
    [
        ((1, 1, 1), "Point or edge"),
        ((1, 1, 0), "Point or edge"),
        ((1, 0, 0), "Unexpected"),
        ((1 + 1e-8, 0, 0), "Unexpected|fragmentation"),
        ((0.9, 0, 0), "Positive overlap"),
    ],
)
def test_unintended_bond(origin, message):
    with pytest.raises(ValueError, match=message):
        pair(origin)


def test_clearance():
    result = pair((1.05, 0, 0))
    assert not result.contact_areas
    with pytest.raises(ValueError, match="missing"):
        pair((1.05, 0, 0), [("lead", "pad")])


@pytest.mark.parametrize("unit", [1, 1e-3, 1e-6])
def test_bonded_current(unit):
    result = pair((1, 0, 0), [("pad", "lead")], unit)
    m = result.space
    assert result.contact_areas[("lead", "pad")] == pytest.approx(unit**2, abs=0, rel=1e-12)
    assert sum(r.tetrahedra for r in result.parts.values()) == len(m.cells)
    assert all(r.relative_error < 1e-12 and r.surface_triangles > 0 for r in result.parts.values())
    sigma = np.where(m.cell_labels == m.region_names.index("lead"), 1.0, 2.0)
    solver = CurrentSolver(mesh=m, conductivity=sigma)
    for name, value in (("x_min", 1.0), ("x_max", 0.0)):
        solver.set_voltage(boundary=m.face_indices(name=name), voltage=value)
    field = solver.solve()
    np.testing.assert_allclose(abs(field.flux[:, 0]) * unit**2, unit / 1.5, rtol=1e-7, atol=0)


def test_four_way_junction():
    with CAD() as cad:
        parts = {str(2 * i + j): [cad.occ.addBox(i, j, 0, 1, 1, 1)] for i in range(2) for j in range(2)}
        contacts = [("0", "1"), ("0", "2"), ("1", "3"), ("2", "3")]
        out = checked_cad_mesh(cad=cad, regions=parts, spacing=0.45, contacts=contacts)
        assert sorted(out.contact_areas) == contacts


def test_void():
    with CAD() as cad:
        block = cad.occ.addBox(0, 0, 0, 2, 2, 2)
        tool = cad.occ.addBox(0.5, 0.5, 0.5, 1, 1, 1)
        [(dim, v)], _ = cad.occ.cut([(3, block)], [(3, tool)])
        result = checked_cad_mesh(cad=cad, regions={"shell": [v]}, spacing=0.4)
    assert result.parts["shell"].mesh_volume == pytest.approx(7e-18, abs=0, rel=1e-12)


@pytest.mark.parametrize("opts,reason", [(dict(max_cells=5), "Generated"), (dict(minimum_ratio=0.99), "mean ratio"), (dict(volume_rtol=0), "volume_rtol")])
def test_limits(opts, reason):
    with pytest.raises(ValueError, match=reason):
        pair((1.1, 0, 0), **opts)


def test_coarse_curve():
    with CAD() as cad:
        sphere = cad.occ.addSphere(0, 0, 0, 1)
        with pytest.raises(ValueError, match="Volume error for sphere"):
            checked_cad_mesh(cad=cad, regions={"sphere": [sphere]}, spacing=0.8, curvature=8)


def test_step_retries(tmp_path):
    from OptiFEM.cad_verification import FitRejected, fit_imported_cad

    path = tmp_path / "sleeve.step"
    with CAD(unit=0.001) as cad:
        a = cad.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
        b = cad.occ.addCylinder(0, 0, -0.1, 0, 0, 1.2, 0.9)
        cad.occ.cut([(3, a)], [(3, b)])
        cad.export_step(path=path)
    data = path.read_bytes()
    options = dict(path=path, spacing=0.00045, part_names=["sleeve"], curvature=12, volume_rtol=0.01, face_rtol=0.01, max_deviation=5e-6, max_cells=100000)
    with pytest.raises(FitRejected, match="Sampled deviation") as caught:
        fit_imported_cad(**options, max_passes=1)
    assert len(caught.value.history) == 1
    fit = fit_imported_cad(**options, max_passes=4)
    assert fit.curvature == 12 * 2 ** (len(fit.history) - 1)
    with pytest.raises(ValueError, match="retry"):
        fit_imported_cad(**options, retry="guess")
    measured = fit_imported_cad(**options, max_passes=5, retry="measured")
    assert len(measured.curvature_history) == len(measured.history)
    assert measured.curvature_history[0] == 12
    assert measured.curvature_history[-1] == measured.curvature
    assert all(1.25 * a <= b <= 2 * a for a, b in zip(measured.curvature_history, measured.curvature_history[1:]))
    assert measured.result.parts["sleeve"].sampled_deviation <= 5e-6
    assert fit.history[0]["sleeve"].sampled_deviation > 5e-6
    last = fit.result.parts["sleeve"]
    assert last.relative_error <= 0.01 and last.worst_face_area_error <= 0.01 and last.sampled_deviation <= 5e-6
    assert path.read_bytes() == data
    assert last.cad_volume == pytest.approx(0.19 * np.pi * 1e-9, rel=1e-8, abs=0)


def test_step_assembly(tmp_path):
    from OptiFEM.cad_verification import fit_imported_cad

    path = tmp_path / "bond.step"
    with CAD(unit=0.001) as cad:
        cad.occ.addBox(0, 0, 0, 1, 1, 1)
        cad.occ.addBox(1, 0, 0, 1, 1, 1)
        cad.export_step(path=path)
    opts = dict(path=path, spacing=0.0004, part_names=["one", "two"])
    with pytest.raises(ValueError, match="Unexpected"):
        fit_imported_cad(**opts)
    result = fit_imported_cad(**opts, contacts=[("two", "one")])
    assert len(result.history) == 1
    assert result.result.contact_areas[("one", "two")] == pytest.approx(1e-6, abs=0, rel=1e-10)
    with pytest.raises(ValueError, match="imported"):
        fit_imported_cad(path=path, spacing=0.0004, part_names=["one"])


def test_trimmed_plane_spacing(tmp_path):
    from OptiFEM.cad_verification import fit_imported_cad

    path = tmp_path / "pad.step"
    with CAD(unit=1e-3) as cad:
        cad.occ.addCylinder(0, 0, 0, 0, 0, 0.3, 1)
        cad.export_step(path=path)
    opts = dict(path=path, part_names=["pad"], spacing=1e-3, curvature=12, max_passes=1, volume_rtol=0.1, face_rtol=0.1)
    coarse = fit_imported_cad(**opts).result.parts["pad"]
    local = fit_imported_cad(**opts, trim_intervals=10).result.parts["pad"]
    assert local.worst_face_area_error < coarse.worst_face_area_error / 2
    assert local.surface_triangles > coarse.surface_triangles
    for intervals in [0, -1, True, 1.5]:
        with pytest.raises(ValueError, match="trim_intervals"):
            fit_imported_cad(**opts, trim_intervals=intervals)
    with pytest.raises(ValueError, match="one solid"):
        fit_imported_cad(**(opts | {"part_names": ["a", "b"]}), trim_intervals=3)


def test_local_quality_repair(tmp_path):
    from OptiFEM.cad_verification import FitRejected, fit_imported_cad

    path = tmp_path / "foil.step"
    with CAD(unit=1e-3) as cad:
        cad.occ.addBox(0, 0, 0, 1, 1, 0.005)
        cad.export_step(path=path)
    raw = path.read_bytes()
    options = dict(path=path, part_names=["foil"], spacing=1e-3)
    initial = fit_imported_cad(**options).result
    target = initial.minimum_ratio * 1.01
    with pytest.raises(ValueError, match="Minimum mean ratio"):
        fit_imported_cad(**options, minimum_ratio=target)
    repair = dict(options, minimum_ratio=target, repair_quality=True)
    with pytest.raises(FitRejected, match="Worst mean ratio") as caught:
        fit_imported_cad(**repair, max_passes=1)
    failure = caught.value.quality_retries[0]
    assert failure.minimum_ratio == pytest.approx(initial.minimum_ratio)
    assert failure.failed_cells == np.count_nonzero(initial.space.cell_quality < target)
    assert 0 < len(failure.sizes_m) <= 16
    assert np.all(np.asarray(failure.centers_m)[:, 2] <= 5e-6)
    with pytest.raises(ValueError, match="Generated"):
        fit_imported_cad(**repair, max_cells=len(initial.space.cells))
    fit = fit_imported_cad(**repair, max_passes=4)
    assert fit.result.minimum_ratio >= target
    assert fit.quality_retries[0] == failure
    assert len(fit.history) == len(fit.curvature_history) == len(fit.quality_retries) + 1
    assert fit.result.parts["foil"].mesh_volume == pytest.approx(5e-12, abs=1e-20)
    assert path.read_bytes() == raw
    for changes in (dict(repair_quality=1), dict(minimum_ratio=0), dict(minimum_ratio=np.nan), dict(part_names=["x", "y"])):
        with pytest.raises(ValueError, match="repair_quality"):
            fit_imported_cad(**(repair | changes))
