"""
Sew an IGES heat sink
=====================

Recover a single solid from the surfaces of a nine-fin heat sink with four mounting holes.

.. raw:: html

   <iframe title="Sew an IGES heat sink" src="../../_static/cad/index.html?model=sink" style="width:100%;height:440px;border:0;border-radius:12px" loading="lazy"></iframe>

Drag to rotate and scroll to zoom. Rotate the fins and inspect the slots. Sewing joins coincident surface edges before meshing. The tolerance here is 0.00001 mm. Keep it well below the smallest gap that should remain open.

Install the optional CAD tools with ``python -m pip install "OptiFEM[cad]"``.
Linux systems also need the GLU library. The interactive preview is precomputed
and remains available without Gmsh. The example creates a temporary IGES file in millimetres, closes the original CAD session and reopens the file in an empty session. Check the solid volume before meshing.

The CAD dimensions and spacing below are in millimetres. OptiFEM converts
the mesh coordinates to metres. The volume comparison converts back to mm³.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/cad_sink.png'

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import OptiFEM as fem

if find_spec("gmsh") is None:
    print("Install OptiFEM[cad] to generate and import the heat sink.")
else:
    with TemporaryDirectory() as directory:
        path = Path(directory) / "heat-sink.igs"
        with fem.CAD(unit=1e-3) as cad:
            plate = cad.occ.addBox(-25, -18, 0, 50, 36, 4)
            fins = [(3, cad.occ.addBox(x - 1, -15, 4, 2, 30, 15)) for x in range(-16, 17, 4)]
            block, _ = cad.occ.fuse([(3, plate)], fins)
            holes = [(3, cad.occ.addCylinder(x, y, -1, 0, 0, 6, 1.65)) for x in [-21, 21] for y in [-13, 13]]
            body, _ = cad.occ.cut(block, holes)
            cad.occ.synchronize()
            original = cad.occ.getMass(*body[0])
            cad.gmsh.write(str(path))
            iges = path.read_bytes()  # Keep a copy after the temporary directory closes.
        with fem.CAD(unit=1e-3) as cad:
            solids = cad.import_iges(path=path, tolerance=1e-5)
            volume = sum(cad.occ.getMass(3, tag) for tag in solids)
            np.testing.assert_allclose(volume, original, rtol=1e-5)
            mesh = cad.mesh(regions={"Heat sink": solids}, spacing=2.4, curvature=18)
    mesh_volume = mesh.measures.sum() * 1e9
    print(f"Solids {len(solids)}, {len(mesh.points):,} nodes and {len(mesh.cells):,} tetrahedra")
    print(f"CAD volume {volume:.2f} mm³, mesh volume {mesh_volume:.2f} mm³")
    print(f"Relative volume difference {abs(mesh_volume / volume - 1):.3%}")
