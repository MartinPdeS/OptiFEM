Quadratic diffusion on mixed cells
===================================

Use the original :doc:`mapped and swept meshes <hybrid>` for scalar,
steady isotropic diffusion with a conforming quadratic field. The mesh
coordinates are in metres. Conductivity and source density can be
scalars or arrays with one entry per original cell in block order.
Prescribe a constant value at each end. Remaining walls are insulated.

.. code-block:: python

   import numpy as np
   from OptiFEM.hybrid import mapped_mesh
   from OptiFEM.hybrid_quadratic import solve_quadratic

   mesh = mapped_mesh(
       x=[0, 0.4, 1], y=[0, 0.7, 1], z=[0, 0.25, 0.6, 1], transition=1
   )
   heat = solve_quadratic(
       mesh=mesh, conductivity=1, source=2, start=0, end=0, rtol=1e-11
   )
   z = heat.points[:, 2]
   print(np.max(abs(heat.values - z * (1 - z))))
   print(-heat.residual[heat.start].sum(), -heat.residual[heat.end].sum())

For unit conductivity in W/(m K) and a 2 W/m³ source, the solution is
temperature rise in K and the reactions are in W. Each end removes 1 W.
In 2D the reactions are per metre of depth. Use the returned ``start``
and ``end`` arrays to include all boundary nodes. Values at original
vertices occupy the first ``len(mesh.points)`` rows. The returned
``blocks`` contain the enriched connectivity in original cell order.
For other Dirichlet constraints, use ``assemble_quadratic`` and pass
its ``matrix`` and ``load`` to ``OptiFEM.ConstrainedSystem``.

Basis and interface conformity
------------------------------

.. list-table::
   :header-rows: 1

   * - Cell
     - Nodes
     - Reference field space
   * - Quadrilateral
     - 9
     - Tensor quadratic
   * - Hexahedron
     - 27
     - Tensor quadratic
   * - Triangular prism
     - 18
     - Quadratic triangle times quadratic line
   * - Tetrahedron
     - 10
     - Complete total degree two
   * - Pyramid
     - 14
     - Rational quadratic with a tensor base

A midpoint is shared by the cells incident on the same pair of
vertices. A quadrilateral face center is shared by its four corner
IDs. The pyramid uses collapsed cube coordinates with apex at
:math:`w=1`. Its interpolation span is

.. math::

   u^i v^j (1-w)^{\\max(i,j)} w^k, \\qquad \\max(i,j)+k\\le 2.

This gives a nine-node tensor quadratic trace on the base and complete
six-node quadratic traces on the four triangular faces. The traces
therefore agree with neighboring hexes, prisms and tetrahedra.
Reference nodal bases and derivatives are tabulated once. Integration
uses four Gauss points per coordinate with collapsed maps on simplex
factors. On nonaffine mappings stiffness integration is approximate.

Validation and limits
---------------------

The example above has 40 cells. At the same solver tolerance, the
lower-order solve with 40 nodes gave maximum original-vertex error
0.01462 K. With 207 quadratic nodes this fell to 1.70e-12 K.
This manufactured field is exactly representable in the enriched
space. General solutions require convergence studies. Reproduce the
patch, conservation and interface checks using
``python -m pytest tests/test_hybrid_quadratic.py``.

Use unmodified ``mapped_mesh`` output. The original geometry is
retained, including the straight chords of polygonal rings.
Integration-point Jacobian checks cannot certify arbitrary imported
or curved elements. Assembly defaults to at most 250,000 unknowns
including prescribed nodes and 12,000,000 local matrix contributions
before sparse compression. Change ``max_dofs`` or ``max_entries`` to
control these counts. They do not limit total process memory.
The CPU solver uses Jacobi-preconditioned conjugate gradients in
double precision. ``relative_residual`` measures the free algebraic
residual. It gives no discretization error guarantee.
