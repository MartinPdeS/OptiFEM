Checked STEP and BREP import
============================

Install the existing ``OptiFEM[cad]`` extra for Gmsh with OpenCASCADE.
Use a trusted local solid model in a new CAD session. The source file
stays unchanged. The context owns the temporary model and closes it
even on rejection. A concurrent live Gmsh session prevents import.

.. code-block:: python

   from OptiFEM.cad_import import checked_import

   with checked_import(path="housing.step") as imported:
       for part in imported.after:
           print(part["name"], part["volume_m3"], len(part["faces"]))
       if len(imported.tags) != 1:
           raise ValueError("Assign each assembly part explicitly.")
       space = imported.cad.mesh(
           regions={"housing": list(imported.tags)}, spacing=0.25
       )

   print(space.measures.sum())  # cubic metres

STEP and STP use the physical units in the file, with coordinates
converted to millimetres. Leave ``unit=1e-3`` for STEP. The spacing
above is 0.25 mm. A BREP file has no agreed physical unit. Set
``unit`` to metres per model unit when importing BREP. For example,
use ``unit=1e-6`` for coordinates expressed in micrometres.

Check the recorded dimensions against a drawing before assigning
materials. The tuple ``tags`` contains live volume tags in the order
of ``after``. Tags can change with any topology operation and expire
at context exit. Avoid carrying saved selections across imports by tag
or array position. Names can be empty or repeated. Use explicit part
bindings and verify supports again on the final model.

Preflight checks
----------------

The importer checks for solids, positive finite volume and face area,
orphan sheets, curves and vertices, non-manifold face incidence,
and edges that fail to occur twice per solid. Seams can occur twice
on one face. Collapsed parameter edges at recognized analytic sphere
and cone poles and at B-spline poles are recorded separately. Each must have one adjacent
face, coincident endpoint tags, unknown curve type and residual length
within 256 machine epsilons of zero relative to the solid diagonal. For B-splines, 33 samples along the edge must traverse
a nonconstant parameter curve and map back to the same vertex within
that tolerance. This sampled check does not prove exact collapse.
Candidate pairs of solids
with overlapping bounding boxes undergo a Boolean intersection check.
Positive intersection volume fails the import. Face contact is allowed.

These checks apply to geometry returned by the exchange reader.
They cannot establish that the reader preserved every source entity,
exclude all self-intersections or certify the final finite elements.
For large assemblies, pairwise checks can be expensive. A failed
preflight raises ``ValueError`` before exposing any live tags.
Inspect the indicated entity in the source model. Export solids
separately from construction geometry.

Optional sewing and preservation
---------------------------------

Set ``heal_tolerance`` in **metres** to request an OpenCASCADE sewing
and solid reconstruction pass. For example, ``heal_tolerance=1e-9``
requests a 1 nm sewing tolerance. The initial model must pass
preflight so there is a measured baseline for comparison. Repair open
shells upstream. The importer refuses a tolerance reaching an existing
nondegenerate edge length and disables the automatic removal of small
edges, small faces and degenerate entities. Choose a tolerance well
below all important gaps and feature dimensions.

The ``before`` and ``after`` snapshots contain one dictionary per solid.
Each includes its tag, name, volume in m³, centroid and bounding box
in metres, sorted edge lengths in metres, pole edge tags and face
records. Faces include type, area in m², centroid, bounds and edge count.
Without sewing, the two snapshots are identical.

After sewing, preflight runs again. Each original solid and face must
have a unique match. Names, surface types and counts must agree.
Centroid displacement and bounding coordinate changes must stay within
the sewing tolerance. Relative changes in edge lengths, areas and
volumes must stay within ``rtol`` (default 1e-8). Missing, merged or
ambiguous entities reject the entire temporary model. These summaries
cannot prove pointwise equality. Review
critical dimensions and interfaces independently after repair.

Run ``python -m pytest tests/test_cad_import.py`` to exercise real
STEP, STP and BREP round trips, meshing, contact, overlap, loose faces,
corrupt input and a volume-preserving displacement during healing.

Periodic seams
--------------

Toroidal trims with a nonpositive angular span or a span exceeding a full
period by over 1e-7 radians are rejected for review. A surface can pass
edge-incidence checks while a trim wraps over itself. This conservative
filter does not prove orientability of arbitrary imported surfaces.
