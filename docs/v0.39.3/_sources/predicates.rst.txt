Robust geometric queries
========================

Use ``OptiFEM.predicates`` to resolve ambiguous geometry decisions, for
example when placing a material seed close to a constrained facet.
Coordinates are finite real numbers in metres. Each query first converts
the inputs to binary64. The signs refer to those coordinates, so roundoff
already introduced by measurement, import or construction remains.
No distance tolerance merges nearby features.

.. code-block:: python

   from math import nextafter
   from OptiFEM.predicates import barycentric, orient2d, point_in_triangle

   triangle = [(0, 0), (1e-9, 0), (0, 1e-9)]
   assert orient2d(*triangle) == 1
   assert barycentric((5e-10, 5e-10), *triangle) == (0.0, 0.5, 0.5)
   assert not point_in_triangle((5e-10, nextafter(5e-10, 1)), *triangle)

Sign conventions
----------------

* ``orient2d(a, b, c)`` and ``orient3d(a, b, c, d)`` return the sign
  of the determinant with edge rows starting at vertex ``a``. The
  origin followed by unit coordinate vectors gives +1. Collinearity
  in 2D and coplanarity in 3D give 0. These functions measure orientation
  only. A nonzero sign alone does not establish a well-conditioned element.
* ``incircle(a, b, c, point)`` and ``insphere(a, b, c, d, point)`` give
  +1 inside, 0 on the circumference or sphere, and -1 outside, for
  either ordering of the defining simplex.
* ``point_in_triangle(point, a, b, c)`` in 2D and
  ``point_in_tetrahedron(point, a, b, c, d)`` in 3D include the boundary.
  ``barycentric(point, *vertices)`` returns weights in vertex order,
  rounding exact determinant ratios to floats. Use the inclusion tests
  for classification because extremely small weights can round to zero.
  A degenerate defining simplex raises ``ValueError`` for these queries
  and for circle and sphere tests.

Intersections
-------------

* ``segments_intersect(a, b, c, d)`` checks closed planar segments AB
  and CD, including point segments and collinear overlap.
* ``triangles_intersect(first, second)`` takes two triples of vertices
  in 2D or 3D and tests separating axes, including in-plane axes for
  coplanar faces. Shared vertices or edges count as contact. When
  checking a surface, account for intended adjacency separately.
* ``ray_triangle_intersection(origin, direction, triangle)`` returns
  the first nonnegative parameter along a 3D ray as a
  ``fractions.Fraction``, or ``None`` for a miss. Coplanar rays are
  clipped against all three edges. With a unit direction the parameter
  is distance in metres. A zero direction raises ``ValueError``.
* ``classify_solid(point, triangles)`` takes a sequence of 3D triangles
  and gives +1 inside, 0 on the surface, and -1 outside. It checks for
  oppositely paired directed edges by coordinate equality. Supply
  embedded, closed shells without self-intersections or non-manifold
  vertices. The edge check alone cannot certify these assumptions.
  Nested shells alternate solid and void. A symbolic perturbation of
  the positive x ray resolves shared-edge and vertex crossings.
  Surface queries reject zero-area triangles.

Numerical method and limits
---------------------------

Orientation and sphere tests evaluate translated determinants in floating
point. For maximum absolute translated component :math:`h`, degree
:math:`k` (2 through 5) and binary64 machine epsilon :math:`\epsilon`,
the filter accepts magnitudes above
:math:`4096\epsilon h^k` within a safe exponent range. The largest
expansion has 72 monomials with fewer than 20 rounding steps per path.
The bound intentionally overestimates the sum of errors. Ambiguous signs
and extreme exponents trigger a fresh evaluation using a common
power-of-two denominator and integer arithmetic on the original
coordinates. Barycentric ratios and 3D surface queries use exact
arithmetic directly.

These are scalar reference queries. Surface classification scans every
face per point. For large meshes use spatial filtering or the native
meshing routines and reserve these checks for candidate pairs and
uncertain decisions.
