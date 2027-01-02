Spatially varying tetrahedral metrics
=====================================

Use a positive definite metric when short edges matter more in one
direction than another. The callback receives physical edge midpoints
in metres and the region index on the current side. It returns either
one 3 by 3 tensor or one per query in inverse square metres. Splits on
either side of a material interface propagate through its whole edge star.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem
   from OptiFEM.spatial_metric import hessian_metric, refine_spatial

   mesh = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
   axis = np.array([1., -1., 0.]) / np.sqrt(2)
   metric = hessian_metric(
       hessian=lambda x, labels: 2 * np.outer(axis, axis),
       max_spacing=2., atol=0.02,
   )
   result = refine_spatial(
       mesh=mesh, field=metric, max_cells=4000,
       nodal=mesh.points @ axis, intersections=False,
   )

This example targets the quadratic field with value (x dot axis) squared.
It transfers a separate linear field exactly. For a constant scalar-field
Hessian H, interpolation error is half the sum over edges of the product
of the endpoint barycentric weights and the edge quadratic form in H.
The sum of the six weight products is at most 3/8. Scaling the absolute
eigenvalues of H by 3/(16 atol) therefore controls this error when every
edge has metric length at most one, up to numerical tolerance.
The maximum spacing sets a floor on metric eigenvalues. For varying
Hessians this is a midpoint heuristic. It cannot certify unsampled
oscillations or estimate PDE discretization error by itself.

Supply conforming, positively oriented linear tetrahedra. The default
checks nonlocal intersections before and after refinement. This can be
expensive. The example skips those checks on a trusted structured cube.
The result verifies material identity and every parent's volume. Use
``result.parent`` for cellwise fields. ``result.nodal`` transfers continuous
linear fields, including complex components. Recompute boundary and
edge selections before solving again. Geometry stays piecewise planar.
The method raises on unresolved targets, invalid tensors or exhaustion
of the round or cell budget. It does not coarsen existing short edges.
