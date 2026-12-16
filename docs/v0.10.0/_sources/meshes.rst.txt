Layered samples
===============

The native mesher aligns grid planes with layers and axis-aligned box
faces. Local refinement bisects selected longest edges in all incident
tetrahedra. Each shared edge receives one midpoint. Sphere surfaces,
rotated solids, Boolean combinations, implicit functions and STL
surfaces are fitted by projecting nearby nodes and cutting edges at
sign changes. Intersections are shared by all incident cells.

Label zero is background. Later regions take precedence in overlaps.
For example, provide absorption coefficients in ``space.region_names``
order and index them with ``space.cell_labels`` before solving.

.. literalinclude:: ../../examples/structured_sample.py
   :language: python

Local mesh control
------------------

For the sample above, add the following before constructing the mesh.

.. code-block:: python

   sample.refine_region(name="Absorber", resolution=0.1e-3, transition=0.4e-3)
   sample.refine_interface(name="Scatterer", resolution=0.08e-3, distance=0.1e-3)
   sample.refine_point(position=(0, 0, 0), resolution=0.05e-3, radius=0.2e-3)
   space = sample.mesh(resolution=0.6e-3, workers=4, optimize=1)
   print(space.quality_report())

A field specifies a target spacing in meters. The smallest target wins.
The transition width interpolates linearly toward the base spacing.
Refinement tests a cell's enclosing ball against each field and compares
its longest edge with 1.45 times the target, allowing for diagonals.
Interfaces also get automatic refinement based on their bounding size.
Parallel workers classify cells and nodes. Topology changes and Python
distance functions run serially.

For an existing linear mesh, call ``space.refine(marked=mask)``. Transfer
piecewise constant data with ``values[child.parent_cells]`` or
``loads[child.parent_facets]``. Refinement preserves the existing faceted
geometry. For better geometry accuracy rebuild from the original sample.

Quality and limits
------------------

Mean-ratio quality is one for a regular simplex and approaches zero for
a degenerate one. Optimization tries constrained smoothing and tetrahedral
two-to-three and three-to-two flips. It fixes exterior and labeled
interface nodes and checks the worst quality in each affected neighborhood.
Thin cuts and slivers can remain. Check the report before solving.

Resolve thin features explicitly. A sign-change test can miss a solid
contained within one cell or multiple crossings of the same edge.
Boolean operations use signed distance combinations and create a
single replacement material. STL imports require consistent orientation,
matching edges and no self-intersections. The importer checks edge incidence
but does not detect self-intersections. For complex CAD meshes,
``from_gmsh`` accepts an already generated linear tetrahedral model.


Quadratic tetrahedra
--------------------

Use ``order=2`` with :func:`OptiFEM.box_mesh` or :meth:`OptiFEM.Sample.mesh`.
To enrich a mesh you already have, including a linear Gmsh import, use
``quadratic = linear.quadratic()``. Labels, cell order, boundary facet order
and the original vertex indices are preserved. Reassemble operators on
the enriched mesh because the field has more degrees of freedom.

Each tetrahedron has four vertices followed by six shared edge midpoints
in local order 01, 12, 20, 03, 13, 23. Exterior triangles have three
vertices followed by the midpoints of 01, 12, 20. The field uses quadratic
polynomials on straight tetrahedra. Curved interfaces retain the mesh's
piecewise planar approximation. For a sphere, refine the geometry before
raising the field order.

In barycentric coordinates the vertex functions are
:math:`L_i(2L_i-1)` and the edge functions are :math:`4L_iL_j`.
Constant source densities still take one value per cell or exterior face.
For a cell of volume :math:`V` the integrated basis weights are
:math:`-V/20` at each vertex and :math:`V/5` at each midpoint.
On a face of area :math:`A` they are zero at each vertex and
:math:`A/3` at each midpoint.

Here P2 means second-degree spatial interpolation. MomentRT uses
the same symbol for an angular expansion of radiance. Changing the
element order leaves the optical diffusion equation unchanged.

See :doc:`gallery/extra/quadratic_tetrahedra` for a comparison at equal node count.
