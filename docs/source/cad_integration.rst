Assembly checks and curved elements
====================================

Install the CAD extra. Supply trusted solids with known units and close
other Gmsh sessions first. Start with :doc:`cad_import`. Use
:doc:`cad_repair` for controlled geometry changes.

Inspect contacts before bonding
-------------------------------

.. code-block:: python

   from OptiFEM.cad_import import checked_import
   from OptiFEM.cad_contacts import classify_contacts

   with checked_import(path="pair.step") as model:
       a, b = model.tags
       for pair in classify_contacts(
           cad=model.cad, parts={"frame": a, "cap": b}, tolerance_m=1e-6
       ):
           print(pair.parts, pair.kind, pair.distance_m, pair.area_m2)

The classifier tests common volume before distance. It fragments copies
of touching solids to distinguish a shared face, edge or point. Positive
distances within the requested tolerance are marked near. Larger gaps
are clearances. Overlap and unresolved topology require review. The
importer already rejects overlaps, so use the classifier directly on a
fresh constructed CAD model to inspect them. Reported areas and volumes
use square and cubic metres. The classifier never authorizes a bond.

A nonzero ``boolean_tolerance_m`` on ``checked_cad_mesh`` or
``fit_imported_cad`` scopes the OpenCASCADE Boolean tolerance to the
fragmentation workflow. The guard checks kernel resolution and rejects
settings within a factor of four of a positive edge length or interpart
clearance. It cannot bound every wall thickness inside one solid. Leave
the option unset when no fuzzy Boolean operation is required.

Recovering from failures
------------------------

.. code-block:: python

   from OptiFEM.cad_verification import fit_imported_cad

   fit = fit_imported_cad(
       path="pair.step", part_names=["frame", "cap"],
       contacts=[("frame", "cap")], spacing=0.0004,
       volume_rtol=0.01, face_rtol=0.02, max_deviation=5e-6,
       retry="balanced", max_passes=4, max_cells=150000,
       recover_generation=True, minimum_ratio=0.01,
       repair_quality=True, optimize_passes=1,
   )
   print(fit.spacing_history_m, fit.curvature_history, fit.generation_failures)

Balanced fitting first reduces bulk spacing on a volume miss, by a
factor of 1.8 times the square root of the normalized error, bounded to
[2, 4]. Other misses use the measured curvature schedule described in
:doc:`cad_verification`. A generation exception from the Gmsh wrapper
or an empty volume block can trigger a fresh import at 75% spacing and
125% curvature resolution. Attempts share one pass budget. Only
completed numerical checks enter ``history``. Every attempt enters
``spacing_history_m`` and ``curvature_history``. Input errors, failed
topology checks and exceeded cell limits remain hard failures. The
cell budget is checked after generation. Use a separate process with
time and memory limits when running a batch.

Constrained smoothing and local flips on linear elements preserve exterior
and material interface facets. The live Gmsh model retains its original
connectivity. Use the returned space for solving and exporting optimized
meshes. Local size fields can target remaining slivers on a subsequent
pass. A failed minimum quality criterion blocks acceptance.

Curved geometry
---------------

.. code-block:: python

   from OptiFEM import CAD
   from OptiFEM.cad_curved import checked_curved_mesh

   with CAD(unit=1e-3) as cad:
       part = cad.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
       fit = checked_curved_mesh(
           cad=cad, regions={"pin": [part]}, spacing=0.45, curvature=20,
           volume_rtol=0.03, face_rtol=0.03, max_deviation=2e-5,
       )
       print(fit.min_jacobian_m3, fit.volume_errors, fit.deviations_m)

The live model is elevated to ten-node tetrahedra after the linear
precursor passes. Spacing here is in model units. Final checks cover
edge-node consistency, region identity, volume and a positive cubic
Bernstein determinant bound with a roundoff margin. A nonpositive
bound may be inconclusive. The code rejects such cells. Quadratic
surface areas use sixth-order triangle quadrature. Deviation is sampled
at quadrature points. The checks cannot rule out every nonlocal overlap
between curved cells. Optional exact intersection tests and the mean
ratio apply to the linear precursor only. Interior flips are incompatible
with elevation. For thin layered Cartesian models see :doc:`metric_blocks`.
