Inspect and repair CAD geometry
===============================

A narrow face may be an intentional thin film. A small hole may be a
coolant channel. Inspect the size report before authorizing any changes.
The context uses a temporary OpenCASCADE model and leaves the original
STEP or BREP file unchanged. Install the ``cad`` extra. Use trusted local
files and close any other Gmsh session first.

.. code-block:: python

   from OptiFEM.cad_repair import repair_cad

   with repair_cad(path="plate.step", feature_size=100e-6) as review:
       for issue in review.issues:
           print(issue)

   # After checking that all identified bores may be filled
   with repair_cad(
       path="plate.step",
       feature_size=100e-6,
       fill_bores=True,
       max_volume_fraction=0.001,
   ) as fixed:
       print(fixed.filled_bores, fixed.residual)
       mesh = fixed.cad.mesh(regions={"plate": list(fixed.tags)}, spacing=0.25)

``feature_size`` and ``sew_tolerance`` use metres. STEP coordinates are
converted to millimetres, so the mesh spacing here is 0.25 mm. For BREP,
set ``unit`` to metres per model unit. All measurements in the report
use SI units. Only ``tags`` and the entity IDs in ``after`` refer to the
final live model. Verify material and boundary selections again before
using a repaired shape.

Reading the report
------------------

* ``source_faces`` records the imported faces and their trim curves.
  ``before``, ``sewn`` and ``after`` record the original solids, intermediate
  solids after optional sewing and final verified solids respectively.
  The original solid list is empty for a loose shell.
* ``issues`` identifies short edges and possible sliver faces on the import.
  A short edge has positive length at most ``feature_size``. A sliver has
  width estimate :math:`2A/P` at most that size and compactness
  :math:`4\pi A/P^2 < 0.1`, using face area and total trim length.
  This heuristic counts seams twice. It can flag genuine thin structures.
  Neither diagnosis triggers automatic deletion.
* For a single solid, ``issues`` also lists eligible cylindrical holes
  after any sewing. ``filled_bores`` records each removed wall, its rim
  curves, supporting faces and analytical volume. ``residual`` lists
  remaining diagnostics. An empty list cannot certify arbitrary geometry.

Sewing detached faces
---------------------

Set ``sew_tolerance`` explicitly to join coincident surface trims and build
a closed solid. For example, use ``sew_tolerance=1e-9`` for a 1 nm joining
radius. Start with one shell. A mixture of solids and loose geometry
fails preflight. The join radius may be at most 0.1% of the shortest
edge. Collapsed poles prevent sewing. Open shells left after sewing,
extra entities, changed face counts and ambiguous face matches fail.

Surface types, areas, bounds, centres and incident trim curves are
compared across the operation. Relative area and length tolerance is
:math:`10^{-8}`. Position changes must fit both the joining radius and
one millionth of the shortest edge. Existing solids must also retain
their identities and volumes. These checks compare measured invariants
and cannot exclude every possible shape change or self-intersection.

Filling small bores
-------------------

``fill_bores=True`` authorizes filling **every recognized bore** at or
below the chosen diameter. Use only on a single part. Recognition expects
a complete cylindrical wall, two equal circular rims, a straight seam
and two distinct planar supports. The tool skips simple blind pockets,
concentric stepped holes and split walls. The centre and both points
just beyond the rim centres must lie outside the material. This test
does not determine the engineering purpose of a feature.

The total permitted added volume defaults to 0.01% of the original
solid and may be raised to at most 1%. A 70 µm diameter through-hole
in a 4 mm by 4 mm plate represents about 0.024% of its remaining volume
and exceeds the default budget. The example permits 0.1%.

OpenCASCADE removes the selected walls in one operation. OptiFEM checks
the actual added volume against the summed cylinder volumes, accounting
for the expected solid centre shift and the restored disk areas and
first moments of both supports. Five interior points along each former
bore axis must now classify as material. All remaining faces and trims must match
the expected geometry. A failed check rejects the temporary model.

Removing isolated tiny trim edges
---------------------------------

Set ``collapse_tolerance`` explicitly in metres to remove very short
edges on one verified solid. The threshold cannot exceed ``feature_size``.
Use it separately from sewing and bore removal. Inspect the dry-run
issues first. A single tiny edge can represent an intentional feature.

All surviving edges must initially exceed or equal 1,000 times the
threshold. Every face and all retained trim occurrences must still
match. When the kernel returns only faces, the procedure reconstructs
one sewn volume from all remaining faces and repeats the solid checks.
The relative volume budget is capped at 1e-8. Review ``collapsed_edges``
for the original edge tags. Apply the same geometry, quality and physics
checks after repair. Matching signatures do not establish pointwise
equivalence of the surfaces.

Some STEP spheres have a pole recorded as an unknown edge with a
roundoff-scale length. When this length is at most one hundred-millionth
of the collapse tolerance, repair keeps the pole in the expected trims
and still checks its type, multiplicity, length and center after healing.
