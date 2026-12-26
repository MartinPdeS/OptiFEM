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
