Sweeping blocks along a curved path
====================================

Use ``sweep_blocks`` to bend a conforming :doc:`Cartesian block grid
<metric_blocks>` into an open path of transverse sections. Each station
is a complete section. Neighboring blocks and grades keep the same node
indices on both sides of their interfaces. The result uses eight-node
trilinear hexahedra and works with :doc:`scalar diffusion <hybrid>`.

A quarter-annulus conductor
------------------------------

The following conductor has inner and outer radii of 2.5 and 3.5 m,
thickness 0.5 m and two concentric blocks. The curved path is sampled
at the refined axial coordinates. Both blocks have unit conductivity
in S/m. The end potentials are 0 and 1 V. All other walls are insulated.

.. code-block:: python

   import numpy as np
   from OptiFEM.metric_blocks import metric_blocks
   from OptiFEM.curved_blocks import sweep_blocks
   from OptiFEM.hybrid import solve_diffusion

   n = 16
   source = metric_blocks(
       x=[-0.5, 0, 0.5], y=[0, 0.5], z=[0, 1],
       metric=np.diag([n**2, 16, n**2]),
   )
   theta = source.axes[2] * np.pi / 2
   zeros = np.zeros_like(theta)
   centers = 3 * np.column_stack((np.cos(theta), zeros, np.sin(theta)))
   tangents = np.column_stack((-np.sin(theta), zeros, np.cos(theta)))
   sweep = sweep_blocks(blocks=source, centers=centers, tangents=tangents)
   solution = solve_diffusion(mesh=sweep.mesh, rtol=1e-12)
   print(sweep.min_jacobian, solution.residual[sweep.mesh.end].sum())

For angular span :math:`\\alpha`, radius limits :math:`a,b`,
thickness :math:`h` and conductivity :math:`\\sigma`, the analytical
potential is :math:`\\theta/\\alpha` in volts. Conductance is
:math:`\\sigma h\\log(b/a)/\\alpha`, giving 0.1071024393 S here.

.. list-table::
   :header-rows: 1

   * - Intervals per radial and angular direction
     - Hexahedra
     - Computed conductance (S)
     - Absolute error (S)
   * - 4
     - 32
     - 0.1071168213
     - 1.44e-5
   * - 8
     - 128
     - 0.1071033258
     - 8.86e-7
   * - 16
     - 512
     - 0.1071024946
     - 5.52e-8

Controlling the sweep
---------------------

Supply one center in metres for each refined z coordinate. Centers
locate the midpoint of the full x and y extents. The optional tangents
define station normals. By default the first and last normals follow
the end chords, and interior normals bisect neighboring chord directions.
Set ``initial_axis`` to define the initial transverse x direction after
projection into the first station plane. Choose an axis well separated
from the first tangent.

The frame follows the minimum rotation between consecutive normals.
``twist`` specifies an additional absolute rotation in radians about each
station normal. ``scale`` multiplies both transverse distances. Each may
be a scalar or one value per station. The returned ``frames`` contain
the two transverse directions and tangent as three rows per station.

The geometry connects corresponding points with straight segments.
Refine the angular or axial sampling to control chord errors.
The source metric, first layer thickness and growth checks apply in
the original Cartesian coordinates. Bending and tapering change physical
edge lengths. Recheck critical spacings in the final mesh. The default
station limit is 4,096. The separation check can have quadratic cost
in station count.

Validity and limitations
------------------------

The sweep checks connectivity against the source tensor lattice and
constructs each shared point once. The result uses read-only arrays.
The following conservative checks apply to the entire trilinear map.

* Each directional derivative within a cell is a convex combination
  of the four parallel reference edge differences divided by that
  direction's reference interval. Outward-rounded interval arithmetic
  encloses these derivatives and the determinant of their matrix.
  The reported ``min_jacobian`` is a lower bound in m³ after scaling
  back to unit reference cubes.
* The enclosure covers every pair of consecutive axial slabs. Any
  segment in such a pair has an average derivative matrix in the same
  enclosure. A strictly positive determinant throughout that enclosure
  means the two endpoints cannot map to the same point.
* For slabs further apart, a separating plane through the midpoint
  of an intervening chord must strictly separate earlier station nodes
  from later ones. This also separates points within cells because the
  trilinear shape functions are nonnegative and sum to one.

The checks can reject valid tightly curved or strongly twisted paths.
Resolve the turn with more stations, reduce section width or change
the path. A path returning to its origin would require explicit seam
identification and is unsupported. Run
``python -m pytest tests/test_curved_blocks.py`` for the analytical
comparison, interface and volume checks, twisted taper and rejection
of local collapse and remote self-contact.
