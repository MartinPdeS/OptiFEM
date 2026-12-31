"""Rebind exterior contacts while local fields act on final assembly topology."""

import json
import numpy as np
import pytest
from OptiFEM import CAD, CurrentSolver
from OptiFEM.cad_import import checked_import
from OptiFEM.cad_selections import capture_selections
from OptiFEM.cad_verification import FitRejected, fit_imported_cad

pytest.importorskip("gmsh")


def stack(path, reverse):
    with CAD(unit=1e-3) as cad:
        boxes = [(0, 0.001), (0.001, 0.2)]
        for z, height in boxes[::-1] if reverse else boxes:
            cad.occ.addBox(0, 0, z, 1, 1, height)
        cad.export_step(path=path)


def test_reordered_bond_with_local_retry(tmp_path):
    path = tmp_path / "stack.step"
    stack(path, True)
    with checked_import(path=path) as m:
        upper, lower = m.tags
        saved = capture_selections(imported=m, parts={"foil": lower, "pad": upper}, faces={"hot": ("foil", m.cad.face(solid=lower, direction="-z")), "cold": ("pad", m.cad.face(solid=upper, direction="+z"))})
    stack(path, False)
    data = path.read_bytes()
    options = dict(path=path, selections=json.loads(json.dumps(saved)), contacts=[("foil", "pad")], spacing=0.001, curvature=16)
    # Some Gmsh builds already meet the DC threshold on the first pass.
    # Check rejection independently, then require repair only when needed.
    options.update(repair_quality=True, minimum_ratio=0.015)
    with pytest.raises(FitRejected, match="Worst mean ratio") as caught:
        fit_imported_cad(**(options | {"minimum_ratio": 1.0}), max_passes=1)
    initial = caught.value.quality_retries[0].minimum_ratio
    fit = fit_imported_cad(**options, max_passes=4)
    assert bool(fit.quality_retries) == (initial < 0.015)
    assert fit.result.minimum_ratio >= 0.015
    assert fit.result.contact_areas[("foil", "pad")] == pytest.approx(1e-6, abs=1e-16)
    space = fit.result.space
    dc = CurrentSolver(mesh=space, conductivity={"foil": 1.0, "pad": 2.0})
    for name, value in (("hot", 1), ("cold", 0)):
        ids = fit.boundaries[name]
        assert space.boundary_measures[ids].sum() == pytest.approx(1e-6, abs=1e-16)
        dc.set_voltage(boundary=ids, voltage=value)
    field = dc.solve()
    assert field.dissipated_power == pytest.approx(1e-6 / (1e-6 + 2e-4 / 2), rel=1e-7)
    assert path.read_bytes() == data
    with pytest.raises(ValueError, match="Unexpected"):
        fit_imported_cad(**(options | {"contacts": []}))
    with pytest.raises(ValueError, match="either"):
        fit_imported_cad(**options, part_names=["foil", "pad"])


def test_trim_partial_bond(tmp_path):
    path = tmp_path / "post.step"
    with CAD(unit=1e-3) as c:
        c.occ.addBox(-1, -1, 0, 2, 2, 0.5)
        c.occ.addCylinder(0, 0, 0.5, 0, 0, 1, 0.4)
        c.export_step(path=path)
    opts = dict(path=path, part_names=["base", "post"], contacts=[("post", "base")], spacing=0.001, curvature=16, volume_rtol=0.08, face_rtol=0.08, max_passes=1)
    initial = fit_imported_cad(**opts)
    fitted = fit_imported_cad(**opts, trim_intervals=10)
    exact = np.pi * (0.4e-3) ** 2
    errors = [abs(r.result.contact_areas[("base", "post")] / exact - 1) for r in (initial, fitted)]
    assert errors[1] < errors[0] / 2 and errors[1] < 0.01
    assert fitted.result.parts["base"].relative_error < 1e-8
