Prism layers on triangular surfaces
===================================

Extrude an oriented triangle patch into a conforming stack of six-node
prisms. The input may be an open patch or a closed shell. Provide indexed
triangles with shared vertices and consistent winding. Supply lengths in
metres. Every triangle gets the same number of layers. The returned
:doc:`hybrid mesh <hybrid>` supports scalar steady diffusion, with
Dirichlet data on the original and final surfaces and insulated sides.

.. code-block:: python

   import numpy as np
   from OptiFEM.prism_layers import prism_layers
   from OptiFEM.hybrid import solve_diffusion

   points = 1e-3 * np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
   layers = prism_layers(
       points=points,
       triangles=[[0, 1, 2], [0, 2, 3]],
       first=50e-6,
       count=3,
       growth=1.5,
       side="positive",
   )
   mesh = layers.mesh
   conductivity = np.array([1.0, 5.0, 2.0])[mesh.blocks[0].intervals]
   field = solve_diffusion(mesh=mesh, conductivity=conductivity)
   print(layers.offsets, layers.min_normal_spacing)
   print(field.residual[mesh.end].sum())

Selecting the extrusion
------------------------

The positive side follows the right-hand normal of each triangle.
Use ``side="negative"`` to reverse the extrusion. For an entirely
closed input, check shell orientation first, including internal void
walls. A reversed shell fails validation. For an open patch, verify
the intended normal direction before assigning wall conditions.

Each surface vertex has a single displacement direction obtained by
normalizing the sum of neighboring unit normals weighted by the
incident corner angles. This shares the column between neighboring
faces. The first column segment has length ``first``. Multiply by
``growth`` for each later segment. The ``offsets`` array contains the
cumulative distances starting at zero. At a corner the projected
normal thickness can be smaller than the column length. Inspect
``min_normal_spacing``, the smallest first-segment projection onto an
incident source face. It does not predict flow resolution or wall y+.

The mesh has one prism block. Its cells are ordered by layer, then
input face. Use ``layers.parent_faces`` to transfer per-face data and
``mesh.blocks[0].intervals`` for layer-dependent coefficients.
``mesh.start`` and ``mesh.end`` contain the original and final column
nodes in input vertex order.

Clearance and validity
----------------------

Provide additional walls as a finite array of independent obstacle
triangles of shape (N, 3, 3) through ``obstacles``. Each must remain
strictly separated, including from the starting surface. Obstacles
are sheets. Their interiors as solids are outside this model.
For opposing walls that both need layers, include both patches
in the input and orient them toward the intervening gap.

* The topology checks reject repeated vertices, duplicate triangles,
  inconsistent edge orientation, non-manifold edges and disconnected
  vertex fans. The input must already share coincident coordinates.
* A prism's first two derivative columns interpolate the bottom and
  top edge vectors. Its third is a barycentric combination of the
  three column displacements. The minimum over independent choices
  of these vectors bounds the determinant throughout the reference
  prism. Exact integer arithmetic evaluates this conservative bound
  on the binary64 coordinates. ``min_jacobian`` reports a lower
  bound in cubic metres.
* Broad-phase bounding boxes and projection checks reduce the pairs
  requiring exact separation of convex hulls. This catches contacts,
  crossings and even obstacle triangles enclosed inside a prism.
  Neighboring prisms can share a warped quadrilateral. When needed,
  the check places them on reflected reference triangles and bounds
  the determinant over the combined derivative columns. A positive
  bound excludes coincident images of distinct points because their
  connecting segment has a nonsingular average derivative.

The method can reject nonintersecting cells if their convex hulls
overlap or the derivative test is inconclusive. The full request
fails on collision or insufficient clearance. Reduce the thickness,
growth or count, or revise the selected surfaces. There is no automatic
corner splitting, local layer termination or interior core filling.
The default 100,000-prism limit controls the output count. Exact
pair testing can be expensive in densely folded patches.

Verification
------------

For unit conductivity, unit height, inner radius 1 m and outer radius
1.5 m, the analytical cylindrical conductance is
:math:`2\\pi/\\log(1.5)=15.496242` S. The source surface uses two
triangles per sector. Both the radial and angular grids refine in
the following comparison.

.. list-table::
   :header-rows: 1

   * - Sectors
     - Radial layers
     - Conductance (S)
   * - 8
     - 2
     - 16.402857
   * - 16
     - 4
     - 15.712466
   * - 32
     - 8
     - 15.549684

Run ``python -m pytest tests/test_prism_layers.py`` for this study,
the series-resistance patch, nested offset geometry, inward collapse,
warped shared sides, opposing front contact and an embedded obstacle.
