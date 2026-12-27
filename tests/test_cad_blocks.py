import numpy as np
import pytest
from OptiFEM import CAD
from OptiFEM.cad_blocks import sweep_boxes
from OptiFEM.cad_import import checked_import
from OptiFEM.hybrid import solve_diffusion

pytest.importorskip("gmsh")


def test_film(tmp_path):
    path = tmp_path / "film.step"
    with CAD(unit=0.001) as c:
        c.occ.addBox(0, 0, 0, 1, 1, 1)
        c.occ.addBox(0, 0, 1.001, 1, 1, 1)
        c.export_step(path=path)
    with checked_import(path=path) as m:
        opts = dict(cad=m.cad, parts=dict(zip(("plate", "cap"), m.tags, strict=True)), metric=np.eye(3) * 4e6, gap_intervals=3)
        with pytest.raises(ValueError, match="Unassigned"):
            sweep_boxes(**opts)
        out = sweep_boxes(**opts, fill="film")
    assert out.volumes_m3["film"] == pytest.approx(1e-12, abs=1e-21)
    assert len(out.fit.mesh.blocks[1].cells) >= 27
    k = out.cell_values({"plate": 10, "film": 0.01, "cap": 10})
    mesh = out.fit.mesh
    sol = solve_diffusion(mesh=mesh, conductivity=k)
    assert sol.residual[mesh.end].sum() == pytest.approx(1e-6 / (2e-3 / 10 + 1e-6 / 0.01), rel=1e-7)
    with pytest.raises(ValueError, match="region"):
        out.cell_values({"film": 1})


def test_partial_patch():
    with CAD(unit=1e-6) as c:
        a = c.occ.addBox(0, 0, 0, 2, 2, 1)
        b = c.occ.addBox(0, 0, 1, 1, 1, 1)
        opts = dict(cad=c, parts={"a": a, "b": b}, metric=np.eye(3) * 1e12, fill="ambient")
        with pytest.raises(ValueError, match="contacts"):
            sweep_boxes(**opts)
        out = sweep_boxes(**opts, contacts=[("a", "b")])
        assert out.contacts_m2["a", "b"] == pytest.approx(1e-12, abs=1e-24)
        assert out.volumes_m3["ambient"] == pytest.approx(3e-18, abs=1e-30)
        with pytest.raises(ValueError, match="max_cells"):
            sweep_boxes(**opts, max_cells=4)


def test_refuse_cylinder():
    with CAD(unit=0.001) as c:
        a = c.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
        with pytest.raises(ValueError, match="boxes"):
            sweep_boxes(cad=c, parts={"a": a}, metric=np.eye(3))
