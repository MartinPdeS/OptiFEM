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
