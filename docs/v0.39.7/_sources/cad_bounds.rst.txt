Strict checks for linear CAD meshes
===================================

Use strict verification when a midpoint or centroid sample could miss a
local geometric defect. For example, a triangle can bridge the opening
of a drilled hole. Every point on the triangle could still lie in the
plane supporting the face. The strict check uses the **trimmed face**
including its rim, so it accounts for the missing material.

Opt in on a fresh CAD model. Supply the allowed mesh deviation and an
independently justified CAD witness error allowance, both in metres.

.. code-block:: python

   from OptiFEM import CAD
   from OptiFEM.cad_verification import checked_cad_mesh

   with CAD(unit=1e-3) as cad:
       part = cad.occ.addCylinder(0, 0, 0, 0, 0, 1, 1)
       report = checked_cad_mesh(
           cad=cad,
           regions={"pin": [part]},
           spacing=0.5,
           curvature=24,
           volume_rtol=0.02,
           face_rtol=0.02,
           strict=True,
           max_deviation=50e-6,
           witness_error_m=1e-9,
       )

   check = report.parts["pin"]
   print(check.sampled_deviation, check.deviation_bound_m)
   assert report.intersections_checked
   assert check.deviation_bound_m <= 50e-6

The example assumes a 1 nm allowance. That number is illustrative.
Establish a bound for your geometry, model units, CAD kernel and exchange
precision. OptiFEM cannot derive this allowance from a sampling run.
If the assumptions below cannot be supported, treat the result as
conditional evidence only.

What the report covers
----------------------

* ``strict=True`` forces the global linear cell intersection checks, even
  with ``intersections=False``. These use integer predicates on the
  represented binary64 geometry for unresolved pairs. The intersection
  option can also be used independently of strict distance verification.
* For **each** boundary triangle of every part, including void walls and
  bonded interfaces, the check bounds the distance from every triangle
  point to the owning trimmed face on the post-fragmentation CAD model.
  ``deviation_bound_m`` is the maximum of these upper bounds for the part.
  It is ``None`` when strict verification is off.
* The existing checks on volume, face area, sampled deviation,
  conformity and declared contacts remain in force. Constrained
  optimization preserves exterior and material-interface facets and
  passes the same intersection option to the optimized mesh checks.

The bound is one-sided. It cannot certify the reverse distance from CAD
to the mesh, two-sided Hausdorff distance, absence of missing CAD
features, wall thickness, or the accuracy of a computed field. Global
cell checks apply to linear tetrahedra and exclude overlaps and
nonconforming contacts in the discrete mesh. They say nothing about
CAD self-intersections before exchange or the quality of curved
higher-order maps.

Why the bound covers the entire triangle
----------------------------------------

For a patch with corners :math:`v_i`, choose a witness :math:`w` near the
owning face :math:`F`. Assume :math:`d(w,F) \\leq \\epsilon`, where
:math:`\\epsilon` is ``witness_error_m``. By convexity of the norm any
point :math:`x=\\sum_i \\lambda_i v_i` on the patch satisfies

.. math::

   d(x,F) \\leq \\epsilon + \\|x-w\\|
   \\leq \\epsilon + \\max_i \\|v_i-w\\|.

The implementation projects the patch centroid, checks the trim in
parameter space and evaluates the surface at accepted parameters.
Outside the trim, it evaluates candidate points on the bounded edge
curves. Any valid witness works. A poor projection may increase the
bound and prevent acceptance.

Unresolved patches are quartered at their edge midpoints. Each leaf
carries the cumulative displacement allowance for rounded midpoints.
Per split, three coordinate ulps at the block scale bound the Euclidean
displacement. A convex combination of perturbed vertices moves by at
most the maximum vertex perturbation. Distances and sums are rounded
outward with ``nextafter``. This argument assumes finite IEEE binary64
arithmetic, correctly rounded elementary arithmetic and square root,
and gradual underflow.

A convex polygonal plane admits a shortcut. Each triangle vertex can
use a different witness, because the corresponding convex combination
of actual face points stays on the face. The implementation recognizes
one straight-edged loop of up to 64 edges and checks that every edge
strictly supports the projected convex hull using orientation predicates.
Holes, concavities and ambiguous projections take the subdivision path.

Assumptions and cost
--------------------

The CAD topology and curve parameter ranges must be valid. The planar
shortcut assumes the reported plane and straight trim vertices faithfully
describe the face and its convexity. The witness allowance must cover
classification errors near trim boundaries, CAD evaluation, conversion
to metres and any geometric representation uncertainty. A zero allowance
asserts exact witnesses and is rarely defensible for real CAD data.

Global intersection testing can dominate runtime. For general trimmed
surfaces, check a small model first. ``checked_cad_mesh`` allows at most
500,000 patch visits and 12 subdivision levels **per face**. It retains
a conservative bound for every unresolved patch. If the bound exceeds
the requested limit the fit is rejected. This can indicate insufficient
verification work even when the mesh itself is accurate. An initial
triangle count exceeding the patch budget or an unusable witness
stops verification.

For targeted inspection, call
``OptiFEM.cad_bounds.bound_face_distance`` with a live ``cad``, a face tag
``face``, a binary64 array ``triangles_m`` of shape ``(n, 3, 3)`` in metres,
``max_deviation`` and ``witness_error_m``. Adjust ``max_patches`` and
``max_depth`` there. Inspect ``upper_m``, ``patches``, ``depth`` and
``convex_plane`` on the returned report. This standalone operation bounds
only the supplied triangles. It does not check ownership or connectivity.
