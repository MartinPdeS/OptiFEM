"""Re-solve the Gmsh as1-tu-203 STEP assembly after extending its base plate."""

import json
from pathlib import Path
import sys
import numpy as np
from OptiFEM import CAD, CurrentSolver

path = Path(sys.prefix) / "share/doc/gmsh/examples/api/as1-tu-203.stp"
if not path.exists():
    raise FileNotFoundError("Install the optional Gmsh examples containing as1-tu-203.stp.")
# Use stable STEP product paths, never the transient OpenCASCADE volume numbers.
plate = "Shapes/as1/PLATE/plate"
potentials = {"-y": 1.0, "+y": 0.0}  # V
conductivity = None
for extension in (0, 15):  # mm
    with CAD(unit=1e-3) as cad:
        parts = cad.import_assembly(path=path, expected=conductivity)
        if not extension:
            conductivity = {name: 2.0 if name == plate else 1.0 for name in parts}  # illustrative S/m
            saved = json.dumps({side: (plate, side, cad.face_signature(solid=parts[plate], face=cad.face(solid=parts[plate], direction=side))) for side in potentials})
        else:
            strip = cad.occ.addBox(0, 150, 0, 180, extension, 20)
            merged, _ = cad.occ.fuse([(3, parts[plate])], [(3, strip)])
            (base,) = merged
            parts[plate] = base[1]
        space, facets = cad.assembly_mesh(parts=parts, boundaries=json.loads(saved), spacing=10)
    coefficients = np.array([conductivity[space.region_names[label]] for label in space.cell_labels])
    solver = CurrentSolver(mesh=space, conductivity=coefficients)
    for side, voltage in potentials.items():
        solver.set_voltage(boundary=facets[side], voltage=voltage)
    field = solver.solve()
    power = np.sum(space.measures * np.sum(abs(field.flux) ** 2, axis=1) / coefficients)
    print("Width (mm), tetrahedra, dissipated power (W)", 150 + extension, len(space.cells), power, flush=True)
    assert np.isfinite(power) and power > 0
