"""
Mesh a STEP assembly
====================

Import all 18 solids of the AS1 mechanical assembly and keep each part in a separate region.

.. raw:: html

   <iframe title="Mesh a STEP assembly" src="../../_static/cad/index.html?model=assembly" style="width:100%;height:440px;border:0;border-radius:12px" loading="lazy"></iframe>

Drag to rotate and scroll to zoom. Rotate the two brackets into view. Use **Cutaway** to inspect the shaft and mounting holes. The mesh view shows exposed tetrahedral faces. Separate labels preserve material choices, but do not define mechanical contacts.

Install the optional CAD tools with ``python -m pip install "OptiFEM[cad]"``.
Linux systems also need the GLU library. The interactive preview is precomputed
and remains available without Gmsh. The file comes from the Gmsh distribution at **examples/api/as1-tu-203.stp**. If your installation omits the examples, set **path** to a local copy.

The CAD dimensions and spacing below are in millimetres. OptiFEM converts
the mesh coordinates to metres. The volume comparison converts back to mm³.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/cad_assembly.png'

from importlib.util import find_spec
from pathlib import Path
import sys
import numpy as np
import OptiFEM as fem

path = Path(sys.prefix) / "share/doc/gmsh/examples/api/as1-tu-203.stp"
if find_spec("gmsh") is None or not path.is_file():
    print("Install OptiFEM[cad] and locate the Gmsh sample file", path)
else:
    with fem.CAD(unit=1e-3) as cad:
        solids = cad.import_step(path=path)
        volume = sum(cad.occ.getMass(3, tag) for tag in solids)
        regions = {f"Part {index}": [tag] for index, tag in enumerate(solids, start=1)}
        mesh = cad.mesh(regions=regions, spacing=8.0, curvature=18)
    mesh_volume = mesh.measures.sum() * 1e9
    print(f"Solids {len(solids)}, {len(mesh.points):,} nodes and {len(mesh.cells):,} tetrahedra")
    print(f"CAD volume {volume:.2f} mm³, mesh volume {mesh_volume:.2f} mm³")
    print(f"Relative volume difference {abs(mesh_volume / volume - 1):.3%}")
