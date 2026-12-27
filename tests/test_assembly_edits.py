"""STEP import and a two-material series resistance reference."""

import json
import numpy as np
import pytest
from OptiFEM import CAD, CurrentSolver

pytest.importorskip("gmsh")


@pytest.mark.parametrize("operation", ["fillet", "chamfer"])
def test_edge_feature(operation):
    with CAD(unit=1e-3) as cad:
        parts, _ = cad.replay(features=[dict(name="block", op="box", origin=[0, 0, 0], size=[1, 1, 1]), dict(name="cut", op=operation, inputs=["block"], directions=["+x", "+z"], size=0.1)])
        loss = 0.005 if operation == "chamfer" else 0.01 * (1 - np.pi / 4)
        assert cad.occ.getMass(3, parts["cut"][0]) == pytest.approx(1 - loss)


def test_step_replay(tmp_path):
    path = tmp_path / "pair.step"
    with CAD(unit=1e-3) as cad:
        cad.occ.addBox(0, 0, 0, 1, 1, 1)
        cad.occ.addBox(1, 0, 0, 1, 1, 1)
        cad.export_step(path=path)
    materials = {"lead": 1.0, "pad": 2.0}
    potentials = {"source": 1.0, "ground": 0.0}
    for length in (1, 1.5):
        with CAD(unit=1e-3) as cad:
            tags = cad.import_step(path=path)
            parts = dict(zip(materials, sorted(tags, key=lambda tag: cad.occ.getCenterOfMass(3, tag)[0]), strict=True))
            if length == 1:
                supports = {}
                for name, part, direction in [("source", "lead", "-x"), ("ground", "pad", "+x")]:
                    face = cad.face(solid=parts[part], direction=direction)
                    supports[name] = (part, direction, cad.face_signature(solid=parts[part], face=face))
                saved = json.dumps(supports)
            else:
                cad.occ.dilate([(3, parts["lead"])], 1, 0, 0, length, 1, 1)
            space, facets = cad.assembly_mesh(parts=parts, boundaries=json.loads(saved), spacing=0.4)
        sigma = np.array([materials[space.region_names[i]] for i in space.cell_labels])
        solver = CurrentSolver(mesh=space, conductivity=sigma)
        for name, value in potentials.items():
            solver.set_voltage(boundary=facets[name], voltage=value)
        field = solver.solve()
        expected = 1e-3 / (length + 0.5)
        np.testing.assert_allclose(abs(field.flux[:, 0]) * 1e-6, expected, rtol=1e-6)


@pytest.mark.parametrize("covered", [False, True])
def test_bored_terminal_exposure(covered):
    """Distinguish a polygonal bore approximation from a genuinely covered terminal."""
    with CAD(unit=1e-3) as cad:
        block = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        tool = cad.occ.addCylinder(-0.1, 0.4, 0.6, 1.2, 0, 0, 0.2)
        cut, _ = cad.occ.cut([(3, block)], [(3, tool)])
        block = cut[0][1]
        parts = {"lead": block}
        if covered:
            parts["pad"] = cad.occ.addBox(-1, 0, 0, 1, 0.15, 1)
        face = cad.face(solid=block, direction="-x")
        supports = {"source": ("lead", "-x", cad.face_signature(solid=block, face=face))}
        if covered:
            with pytest.raises(ValueError, match="exposure"):
                cad.assembly_mesh(parts=parts, boundaries=supports, spacing=0.25)
        else:
            space, facets = cad.assembly_mesh(parts=parts, boundaries=supports, spacing=0.25)
            area = space.boundary_measures[facets["source"]].sum()
            assert area == pytest.approx((1 - np.pi * 0.2**2) * 1e-6, rel=0.003)
