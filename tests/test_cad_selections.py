"""Physical assignments across fresh CAD sessions and remeshing."""

import json

import numpy as np
import pytest

from OptiFEM import CAD, CurrentSolver
from OptiFEM.cad_import import checked_import
from OptiFEM.cad_selections import capture_selections, mesh_selections

pytest.importorskip("gmsh")


def _make(path, positions):
    with CAD(unit=1e-3) as cad:
        for x in positions:
            cad.occ.addBox(x, 0, 0, 1, 1, 1)
        cad.occ.synchronize()
        cad.gmsh.write(str(path))


def _pair(path, terminal="+x"):
    _make(path, [0, 1])
    with checked_import(path=path) as model:
        a, b = sorted(model.tags, key=lambda tag: model.cad.occ.getCenterOfMass(3, tag)[0])
        parts = dict(left=a, right=b)
        faces = dict(source=("left", model.cad.face(solid=a, direction="-x")), drain=("right", model.cad.face(solid=b, direction=terminal)))
        data = capture_selections(imported=model, parts=parts, faces=faces)
        serialized = json.dumps(data, allow_nan=False)
        assert '"tag"' not in serialized
        return json.loads(serialized)


@pytest.mark.parametrize("suffix", [".step", ".brep"])
def test_reorder_and_remesh(tmp_path, suffix):
    saved = _pair(tmp_path / ("first" + suffix))
    path = tmp_path / ("second" + suffix)
    _make(path, [1, 0])
    counts = []
    for spacing in (0.45, 0.21):
        with checked_import(path=path) as model:
            assert model.after[0]["center_m"][0] > model.after[1]["center_m"][0]
            assembly, faces = mesh_selections(imported=model, selections=saved, spacing=spacing, contacts=[("left", "right")])
        space = assembly.space
        counts.append(len(faces["source"]))
        for name, x in (("source", 0), ("drain", 2e-3)):
            ids = faces[name]
            assert not ids.flags.writeable
            np.testing.assert_allclose(space.points[space.boundary_facets[ids], 0], x, atol=1e-14)
            assert space.boundary_measures[ids].sum() == pytest.approx(1e-6, abs=1e-15)
        # Compare with two series resistors, each length 1 mm and area 1 mm².
        solver = CurrentSolver(mesh=space, conductivity={"left": 1.0, "right": 2.0})
        solver.set_voltage(boundary=faces["source"], voltage=1)
        solver.set_voltage(boundary=faces["drain"], voltage=0)
        field = solver.solve()
        np.testing.assert_allclose(field.flux[:, 0], 1e3 / 1.5, rtol=1e-7)
        x = space.points[:, 0] * 1e3
        expected = 1 - (np.minimum(x, 1) + 0.5 * np.maximum(x - 1, 0)) / 1.5
        np.testing.assert_allclose(field.potential, expected, atol=1e-8)
    assert counts[1] > counts[0]


def test_curved_wall(tmp_path):
    path = tmp_path / "cylinder.brep"
    with CAD(unit=1e-3) as cad:
        cad.occ.addCylinder(0, 0, 0, 0, 0, 2, 1)
        cad.occ.synchronize()
        cad.gmsh.write(str(path))
    with checked_import(path=path) as model:
        (wall,) = [f["tag"] for f in model.after[0]["faces"] if f["kind"] == "Cylinder"]
        saved = capture_selections(imported=model, parts={"rod": model.tags[0]}, faces={"side": ("rod", wall)})
    with checked_import(path=path) as model:
        assembly, faces = mesh_selections(imported=model, selections=saved, spacing=0.4, curvature=40)
    space = assembly.space
    assert space.boundary_measures[faces["side"]].sum() == pytest.approx(4 * np.pi * 1e-6, rel=0.01, abs=0)
    coords = space.points[space.boundary_facets[faces["side"]]]
    np.testing.assert_allclose(np.linalg.norm(coords[:, :, :2], axis=-1), 1e-3, atol=1e-13)


def test_internal_contact_rejected(tmp_path):
    path = tmp_path / "pair.step"
    saved = _pair(path, terminal="-x")
    with checked_import(path=path) as model, pytest.raises(ValueError, match="exterior"):
        mesh_selections(imported=model, selections=saved, spacing=0.45, contacts=[("left", "right")])


@pytest.mark.parametrize("positions, reason", [([0, 2], "absent"), ([0, 1, 2], "count")])
def test_changed_geometry(tmp_path, positions, reason):
    path = tmp_path / "pair.step"
    saved = _pair(path)
    _make(path, positions)
    with checked_import(path=path) as model, pytest.raises(ValueError, match=reason):
        mesh_selections(imported=model, selections=saved, spacing=0.45)


def test_ambiguous_and_invalid(tmp_path):
    path = tmp_path / "pair.step"
    saved = _pair(path)
    with checked_import(path=path) as model:
        with pytest.raises(ValueError, match="ambiguous"):
            mesh_selections(imported=model, selections=saved, spacing=0.45, tolerance=0.002)
        with pytest.raises(ValueError, match="exactly once"):
            capture_selections(imported=model, parts={"left": model.tags[0]}, faces={})
        with pytest.raises(ValueError, match="Unknown"):
            capture_selections(imported=model, parts=dict(zip(("left", "right"), model.tags)), faces={"tip": ("left", 999)})
        with pytest.raises(ValueError, match="version"):
            mesh_selections(imported=model, selections={**saved, "version": True}, spacing=0.45)
        saved["parts"]["right"]["faces"][0]["center_m"][0] = float("nan")
        with pytest.raises(ValueError, match="finite"):
            mesh_selections(imported=model, selections=saved, spacing=0.45)


def test_ambiguous_faces_on_single_part(tmp_path):
    path = tmp_path / "cube.brep"
    _make(path, [0])
    with checked_import(path=path) as model:
        (cube,) = model.tags
        face = model.cad.face(solid=cube, direction="+z")
        saved = capture_selections(imported=model, parts={"block": cube}, faces={"top": ("block", face)})
        with pytest.raises(ValueError, match="ambiguous"):
            mesh_selections(imported=model, selections=saved, spacing=0.45, tolerance=0.002)
