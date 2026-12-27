"""Resize a STEP conductor while retaining terminals and conductivities (requires Gmsh)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from OptiFEM import CAD, CurrentSolver

with TemporaryDirectory() as folder:
    path = Path(folder) / "pair.step"
    with CAD(unit=1e-3) as cad:
        cad.occ.addBox(0, 0, 0, 1, 1, 1)
        cad.occ.addBox(1, 0, 0, 1, 1, 1)
        cad.export_step(path=path)
    # Coordinates in mm, conductivities in S/m and potentials in V.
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
        print("Lead length (mm), current (mA)", length, abs(field.flux[:, 0]).mean() * 1e-3)
        np.testing.assert_allclose(abs(field.flux[:, 0]) * 1e-6, expected, rtol=1e-6)
