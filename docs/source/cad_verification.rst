Verifying CAD before a solve
============================

Use this opt-in path for assemblies of disjoint or face-bonded solids.
Each part needs a unique name and one solid. Start with
:doc:`cad_import` to identify parts by their dimensions and centres.
External names can repeat. Recheck the order when a supplier changes
a file. A reversed assignment can exchange materials even on a valid mesh.

File workflow
-------------

.. code-block:: python

   from OptiFEM.cad_verification import fit_imported_cad

   fit = fit_imported_cad(
       path="sleeve.step", part_names=["sleeve"],
       spacing=0.45e-3, volume_rtol=0.01, face_rtol=0.01,
       max_deviation=5e-6, curvature=12, max_passes=3,
       max_cells=100000,
   )
   for step in fit.history:
       print(step["sleeve"])
   space = fit.result.space
   print(fit.result.minimum_ratio)

Specify spacing and deviation in metres for the file workflow.
BREP also requires the correct scale in metres per coordinate unit.
STEP readers convert to millimetres. The function snapshots the input
file, opens a new model each pass and checks that part signatures stay
the same. It doubles the curvature setting only after missing an area,
volume or deviation tolerance. It never requests sewing or deletes small
features. A FitRejected exception includes the measured history after
exhausting passes. Contact, topology and count failures stop
the run immediately. Quality failures also stop unless local repair is enabled.

To control the cost of retries, use ``retry="measured"``. This option
estimates the next curvature count from the worst measured error divided
by its tolerance across all parts. It assumes second-order chord error,
takes the square root of 1.1 times this ratio, clamps the multiplier to
1.25 through 2 and rounds the new count up. Every new mesh still has to
pass all checks. Inspect ``fit.curvature_history`` alongside ``fit.history``.
The default ``retry="double"`` retains the original doubling schedule.
Neither schedule guarantees convergence on trimmed or tiny faces.

The surface check compares every CAD face area to the sum of its
triangulated areas. It projects the three edge midpoints and centroid
of every triangle onto its owning CAD surface. Distances are sampled,
one-sided and relative to the supporting surface. They cannot bound the
whole trimmed face, resolve every narrow feature or certify wall thickness.
The default volume and per-face area limits for file fitting are both 1%.
Set max_deviation explicitly for features with a known geometric tolerance.

Assembly workflow
-----------------

.. code-block:: python

   from OptiFEM import CAD
   from OptiFEM.cad_verification import checked_cad_mesh

   with CAD(unit=1e-3) as cad:
       lead = cad.occ.addBox(0, 0, 0, 1, 1, 1)
       pad = cad.occ.addBox(1, 0, 0, 1, 1, 1)
       result = checked_cad_mesh(
           cad=cad, regions={"lead": [lead], "pad": [pad]},
           spacing=0.4, contacts=[("lead", "pad")],
           face_rtol=0.01, minimum_ratio=0.1,
       )
   print(result.contact_areas)  # square metres

Here spacing and local sizes use CAD model units, as in CAD.mesh.
Deviation is still in metres. Call the function once on a fresh context.
Fragmentation changes the live model. Contact pairs mean shared
finite-area interfaces with common nodes. They do not impose electrical
or thermal contact resistance. No contact is expected by default.
Verify the returned area against the drawing when partial contact matters.

The checker rejects positive-volume overlap, a missing part, a change
in part volume from fragmentation, missing surface elements, inverted or
duplicate tetrahedra, unexpected bonds and unconnected point or edge
junctions. At a shared vertex, interfaces through that vertex must link
the participating parts. A four-way bonded junction can therefore pass.
Named overlapping constructions with intentional material precedence
still use the existing CAD.mesh path. Resolve overlaps explicitly before
using this stricter path.

Scope and costs
---------------

* Linear tetrahedra only. For a trusted conforming solid the default checks
  local incidence and orientation. Set intersections=True for additional
  exact nonlocal mesh checks on small models. These can be expensive.
* The cell limit is applied after Gmsh generation and before native space
  creation. It cannot bound temporary CAD or meshing memory. Use trusted
  inputs, realistic spacing and resource limits for large jobs.
* If OpenCASCADE rounds a gap into contact, the declared contact list
  can catch a new bond. It cannot recover sub-tolerance geometry.
* Passing these checks says nothing about a particular solver error.
  Verify convergence of the intended observable independently.

Planar faces with curved boundaries
-----------------------------------

A narrow flat face can have a large area error even when its supporting
plane has zero curvature. Pass ``trim_intervals=5``
to ``fit_imported_cad`` to apply a local spacing target to each planar
face with at least one nonlinear boundary edge. The target is the square
root of face area divided by the requested count. Each size field includes
the bounding curves. The smallest applicable target wins. Global spacing
is never relaxed. Use this selectively because small faces can raise the
cell count considerably. For assemblies the engine creates the size fields
after Boolean fragmentation. It evaluates final planar faces and their
boundary curves, including patches created by partial contact.

For example, the FreeCAD IDF capacitor model CAP_50SGV_8_10.stp gave a
15.64% maximum face area error at curvature 16 with a spacing of one
twelfth of the solid diagonal. Curvature 22 with five trim intervals
reduced this to 0.39% in 11,800 tetrahedra. This is a joint change to
curvature and local spacing. Always check element quality separately.
Pass ``minimum_ratio`` to reject a low tetrahedron mean ratio even if
the geometry error meets its tolerance.

Repairing low mean ratios
-------------------------

To retry solids or assemblies with thin tetrahedra, specify both
a threshold and a pass budget. Here 0.01 is a diagnostic floor for a
specific study. Choose the actual threshold using your physics and
convergence requirements.

.. code-block:: python

   from OptiFEM.cad_verification import FitRejected, fit_imported_cad

   try:
       fit = fit_imported_cad(
           path="component.step", part_names=["body"], spacing=0.25e-3,
           minimum_ratio=0.01, repair_quality=True, max_passes=4,
           max_cells=500000, retry="measured",
       )
   except FitRejected as error:
       for attempt in error.quality_retries:
           print(attempt.pass_number, attempt.failed_cells, attempt.centers_m[0])
       raise
   print(fit.result.minimum_ratio, fit.quality_retries)

Only a mesh passing the geometry checks can propose local refinements.
Each attempt selects up to 16 tetrahedra in increasing mean ratio order.
Ties use the original cell index. A spherical size field is centred at
each selected centroid. Its radius and outer transition thickness each
equal 1.25 times the longest edge. Its size target is the smaller of one
quarter of that edge and half the global spacing. Earlier fields and
optional trimmed-face fields remain active. The engine requests the
smallest applicable size and regenerates from the same file snapshot.

All attempts share one pass budget, including geometric retries.
The engine rechecks geometry and element quality on every candidate.
An exhausted quality budget raises FitRejected with the failed count
and worst location in metres. The final proposed fields on that exception
have not been applied. Counts, topology and CAD failures can also raise
ValueError before another retry. The cell limit is checked after Gmsh
generation. A local size change can produce new slivers elsewhere and
increase solution error. Check the physical quantity of interest on
independently refined grids.

Keeping named terminals through assembly fitting
-------------------------------------------------

Use the JSON output of :doc:`cad_selections` instead of an ordered
list of part names. The following example assumes a bonded stack
with two saved exterior terminals. The electrodes are equipotential
electrical contacts at prescribed voltage.

.. code-block:: python

   import json
   from pathlib import Path
   from OptiFEM import CurrentSolver
   from OptiFEM.cad_verification import fit_imported_cad

   fit = fit_imported_cad(
       path="foil.step", selections=json.loads(Path("foil.json").read_text()),
       spacing=1e-3, contacts=[("foil", "pad")], curvature=16,
       repair_quality=True, minimum_ratio=0.015, max_passes=4,
   )
   dc = CurrentSolver(mesh=fit.result.space, conductivity={"foil": 1., "pad": 2.})
   dc.set_voltage(boundary=fit.boundaries["hot"], voltage=1.)
   dc.set_voltage(boundary=fit.boundaries["cold"], voltage=0.)
   print(dc.solve().dissipated_power)

The fitter checks part and face signatures after each import. Exterior
facet indices belong only to the returned space. If an assigned terminal
has split, moved or become interior, the assignment needs review. The
contact list must describe all bonded pairs. Supplying part_names alone
still uses the source order and returns an empty boundaries mapping.

Quality fields use physical coordinates across the assembly. A refinement
near a bond can affect both materials. The final sizing field takes the
minimum across local repair, planar trim and automatic clearance fields.
No material is inferred from proximity. The assembly checks reject
undeclared bonds, missing bonds, overlaps and point-only connections.

Projection and recovery
-----------------------

Analytic distances cover planes, spheres, circular cylinders and ring
tori. For B-splines a local least-squares iteration starts at interpolated
face parameters. Seam crossings, singular derivatives and unresolved
iterations fall back to the kernel projector. A local candidate gives
an upper estimate of distance to the supporting surface. The face
triangulation and area checks remain independent. See :doc:`cad_integration`
for bounded generation retries, balanced fitting and curved elements.
