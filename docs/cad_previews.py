"""Rebuild offline CAD geometry data from the three executable gallery examples."""

from base64 import b64encode
from gzip import compress
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import numpy as np
import OptiFEM as fem

docs = Path(__file__).parent
output = docs / "source/_static/cad"
for slug, title in [("assembly", "AS1 assembly"), ("component", "Machined component"), ("sink", "Finned heat sink")]:
    example = runpy.run_path(str(docs / f"examples/3D/cad_{slug}.py"))
    if "mesh" not in example:
        raise RuntimeError(f"Missing Gmsh or sample data for {slug}")
    mesh = example["mesh"]
    if not np.all(mesh.measures > 0) or abs(example["mesh_volume"] / example["volume"] - 1) > 0.01:
        raise ValueError(f"Check mesh orientation and volume for {slug}")
    data = dict(title=title, file=example["path"].name, nodes=len(mesh.points), tetrahedra=len(mesh.cells), coordinates=(mesh.points * 1e3).round(5).ravel().tolist(), cells=mesh.cells.ravel().tolist(), exterior=mesh.boundary_facets.ravel().tolist())
    # Sample the original CAD surfaces independently of the volume discretization.
    with TemporaryDirectory() as directory, fem.CAD(unit=1e-3) as cad:
        if slug == "sink":
            path = Path(directory) / data["file"]
            path.write_bytes(example["iges"])
            solids = cad.import_iges(path=path, tolerance=1e-5)
        else:
            solids = cad.import_step(path=example["path"])
        cad.occ.synchronize()
        data["solids"] = len(solids)
        cad.gmsh.option.setNumber("Mesh.MeshSizeMax", {"component": 1.9, "assembly": 8, "sink": 2.4}[slug])
        cad.gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 64)
        cad.gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        cad.model.mesh.generate(2)
        tags, xyz, _ = cad.model.mesh.getNodes()
        mapping = np.zeros(int(tags.max()) + 1, dtype=int)
        mapping[tags] = np.arange(len(tags))
        data["xyz"] = xyz.round(5).tolist()
        data["parts"] = []
        for solid in solids:
            faces = cad.model.getBoundary([(3, solid)], oriented=False)
            triangles = np.concatenate([cad.model.mesh.getElementsByType(2, tag)[1] for _, tag in faces])
            data["parts"].append(mapping[triangles].tolist())
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    encoded = b64encode(compress(payload, mtime=0)).decode()
    (output / f"{slug}.js").write_text(f'window.cadData = "{encoded}";\n')
