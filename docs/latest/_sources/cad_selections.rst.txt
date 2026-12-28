Reusing CAD selections after reimport
=====================================

Use named geometric selections when an exchange file may change its
entity numbering or product order. The workflow below binds two solids
and two exterior terminals, saves the geometry in JSON and verifies it
again when generating a new tetrahedral mesh.

Capture the assignments
-----------------------

The example assumes two 1 mm cubes in series along x, sharing the
plane at x = 1 mm. Verify the part locations in the original file
before assigning materials. The live tags are only used during capture.

.. code-block:: python

   import json
   from pathlib import Path
   from OptiFEM import CurrentSolver
   from OptiFEM.cad_import import checked_import
   from OptiFEM.cad_selections import capture_selections, mesh_selections

   with checked_import(path="pair.step") as model:
       left, right = sorted(model.after, key=lambda p: p["center_m"][0])
       a, b = left["tag"], right["tag"]
       saved = capture_selections(
           imported=model,
           parts={"lead": a, "pad": b},
           faces={
               "source": ("lead", model.cad.face(solid=a, direction="-x")),
               "ground": ("pad", model.cad.face(solid=b, direction="+x")),
           },
       )
   Path("terminals.json").write_text(json.dumps(saved, allow_nan=False))

Assign every solid a distinct name. Each selected face belongs to one
part and receives one name. A face may be curved. Choose its tag from
the corresponding part's ``faces`` in the :doc:`checked import <cad_import>`.
For multiple boundary conditions on one face, reuse the same selection.

Resolve the geometry and solve
------------------------------

.. code-block:: python

   saved = json.loads(Path("terminals.json").read_text())
   with checked_import(path="reordered.step") as model:
       assembly, terminal = mesh_selections(
           imported=model,
           selections=saved,
           spacing=0.25,
           contacts=[("lead", "pad")],
       )

   space = assembly.space
   solver = CurrentSolver(mesh=space, conductivity={"lead": 1.0, "pad": 2.0})
   solver.set_voltage(boundary=terminal["source"], voltage=1)
   solver.set_voltage(boundary=terminal["ground"], voltage=0)
   field = solver.solve()
   print(field.flux[:, 0].mean())  # A/m²

Use a fresh import for each mesh. Spacing uses CAD model units,
millimetres for STEP. Pass other checked meshing options through
``mesh_selections``. Declare all expected face contacts.
Each output array indexes ``space.boundary_facets`` on this mesh only.
Save the geometric selections for subsequent meshes.

Matching rules and limits
-------------------------

* Version 1 stores SI geometry. Matching uses position, bounding box,
  volume, face area, surface type and edge count. Solid tags, mesh
  indices and product order are excluded. The default absolute length
  tolerance is 1e-12 m. The relative area and volume tolerance is 1e-8.
* Every recorded solid and face requires a unique match, including
  unselected faces. After fragmentation the selected face must still
  exist on its assigned part and remain fully exposed. Each Gmsh surface
  triangle is mapped to a solver facet by its three shared volume nodes.
  Internal, split, missing and ambiguous selections raise ``ValueError``.
  Review the geometry and capture the intended selections again.
* This workflow preserves assignments at **fixed world locations**.
  It cannot track a physical component that trades places with an
  identical component. Geometric summaries also cannot distinguish
  every possible shape modification. Verify material changes,
  translations, rotations and redesigns independently before reuse.

Run ``python -m pytest tests/test_cad_selections.py`` to exercise fresh
STEP and BREP exports with reversed part order at two spacings.
The two-material test checks the piecewise linear potential and the
series-resistance current density of 666.667 A/m² for a 1 V drop.
Other tests cover the curved wall of a cylinder, a buried terminal,
ambiguous matches and changed geometry.
