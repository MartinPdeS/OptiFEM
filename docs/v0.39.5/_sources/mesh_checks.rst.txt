Checking mesh geometry and assignments
======================================

For a small imported linear mesh run these checks on raw arrays before
constructing a function space. This example uses a unit cube in metres.

.. code-block:: python

   from OptiFEM import box_mesh
   from OptiFEM.mesh_checks import quality_metrics, validate_mesh
   from OptiFEM.selections import Selection

   cube = box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
   data = dict(points=cube.points, cells=cube.cells)
   print(validate_mesh(**data, require_positive=True, expected_measure=1))
   metrics = quality_metrics(**data)
   print(metrics["min_dihedral_deg"].min())
   port = Selection.capture(space=cube, name="Inlet", kind="boundary",
                            entities=["x_min"])
   child = cube.refine(marked=[0, 5])
   inlet = port.resolve(space=child)
   print(child.boundary_measures[inlet].sum())

Checks and cost
---------------

``validate_mesh`` rejects duplicate coordinates, orphan nodes, repeated
elements, unresolved Jacobians, non-manifold facets and same-side adjacent
cells. The native space accepts either winding but rejects local overlap
and duplicate cells. Positive winding is optional on import. The box and
sample generators and adaptive grid export use positive winding.

The default global check sweeps bounding boxes and uses integer separating
planes on exact binary64 inputs. Two cells may meet only on the simplex
spanned by shared nodes. This catches hanging nodes, crossings and containment.
The sweep can approach quadratic cost with many overlapping boxes. Use it
on small verification problems. For large trusted grids,
``intersections=False`` explicitly skips this stage and returns
``intersections_checked=False``. The sorted facet table needs memory
proportional to the cell count. Expected measure uses relative tolerance
``rtol`` with no absolute floor. Net area or volume alone cannot locate a
hole or prove that a boundary matches its CAD source.

``validate_surface(triangles=...)`` accepts an array of shape (F, 3, 3) in
metres and returns counts of vertices, edges, faces and connected shells.
It checks exact vertex matches, face degeneracy, duplicates, directed edge
incidence, connected vertex rings and triangle intersections. STL import
runs this check before fitting. Separate closed shells are allowed.
The returned ``reversed_shell_seeds`` lists one face per shell that
disagrees with even-odd nesting. The outer shell points outwards, a cavity
points inwards, and nested islands point outwards again. STL fitting uses
absolute solid angle and allows a global reversal. Mixed winding relative
to nesting raises an error. Verify that even-odd filling represents your
physical model.

To explicitly repair winding, call
``fixed, report = orient_surface(triangles=triangles)`` from the same
module. Review ``report["changes"]`` for each face index and its old and
new vertex order. The returned array is independent of the input.
The method propagates edge orientation, signs each shell by exact enclosed
volume and rechecks the full result in ``report["after"]``.
Open, non-orientable, duplicate or intersecting surfaces require manual
review. No automatic welding or deletion occurs.
For scalar geometry queries see :doc:`predicates`.

Linear metrics
--------------

Each array has one entry per cell. For dimension d, let J contain edge
vectors from vertex zero and B be the corresponding unit regular simplex
matrix. Let W = J B⁻¹. Lengths are in metres.

* ``jacobian`` is det J. ``signed_measure`` divides it by d factorial
  to obtain m² or m³. Other metrics ignore orientation.
* ``scaled_jacobian`` divides abs(det J) by the largest product of incident
  edge lengths at any corner. Regular values are √3/2 and 1/√2.
* ``mean_ratio`` is d × abs(det W)^(2/d) divided by the squared Frobenius
  norm of W. ``condition`` divides the largest singular value of W by
  the smallest. Both equal one on a regular simplex.
* ``aspect_ratio`` divides longest by shortest edge. ``radius_ratio``
  is d times the inradius over circumradius. Edge lengths alone can miss
  a nearly coplanar sliver.
* ``min_angle_deg`` and ``max_angle_deg`` are interior angles for triangles.
  ``min_dihedral_deg`` and ``max_dihedral_deg`` use interior facet angles
  for tetrahedra. ``skewness`` is the largest deviation from arccos(1/d)
  divided on each side by the available angle to zero or 180 degrees.
* ``neighbor_size_ratio`` uses the d-th root of unsigned measure as size.
  Each entry is the maximum larger-to-smaller ratio over facet neighbors
  or one for an isolated cell. Validate connectivity first.

``batch`` limits temporary dense geometry arrays. The returned arrays and
facet sort still span the whole mesh. Compare quality with the intended
anisotropy in wall layers. These formulas apply to linear simplices only.
The native quadratic triangle check also tests determinant minima between
quadrature points. For quadratic tetrahedra use the Bernstein bounds
described in :doc:`meshes`.

Named supports
--------------

Capture a selection on a validated linear space. Store it with
``dataclasses.asdict`` and reload with ``Selection(**record)``. Resolve
on every new mesh before assigning a load or material.

* ``region`` takes one material name and returns cell indices.
* ``interface`` takes two distinct material names and returns shared facet
  connectivity. The selection covers the full interface.
* ``boundary`` takes one Cartesian bound such as ``x_min`` and returns
  boundary facet indices. Adjacent material names and coverage are checked.
* ``periodic`` takes opposite Cartesian bounds such as
  ``["x_min", "x_max"]`` and returns an array of node pairs in that order.
  The two sides must have identical transverse coordinates, facet
  connectivity under translation and adjacent material labels. This
  checks mesh compatibility before constraints are assembled.
* ``edge`` takes d−1 distinct bounding axes and returns node pairs.
  ``vertex`` takes d bounds and returns a single node index in an array.

The signature groups flat patches by exact rational plane and cancels
internal edges and collinear subdivisions. A new triangulation of the same
planar patch is acceptable. A moved corner, curved refit or even a rounding
change in a plane can require review. Resolve failures stop assignment.
Keep separate identifiers in the source model for physically distinct
parts occupying identical supports. These checks do not infer CAD intent,
match partial ports, or handle rotational periodicity.
