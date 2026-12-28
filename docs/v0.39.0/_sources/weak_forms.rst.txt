Build a coupled weak form
=========================

Use this interface when the equations you want to solve share a mesh.
You choose the unknowns, integrate the terms of each equation, and decide
which degrees of freedom to constrain. OptiFEM scatters the contributions
into a sparse matrix and prepares a solver for repeated loads.

Temperature and heat flux
-------------------------

Consider a square with the left edge held at a reference temperature and the
right edge 10 K warmer. Insulate the top and bottom. Let :math:`T` denote
temperature rise, :math:`q` heat flux, :math:`k` conductivity and :math:`L`
the side length. For steady conduction without internal heating, minimize

.. math::

   \int_\Omega \left( |q + k\nabla T|^2 +
   L^2 |\nabla\cdot q|^2 \right)\,d\Omega .

The first term measures the mismatch with Fourier's law. The second
measures local energy imbalance. Multiplying the divergence by the side
length puts both residuals in W/m². Expanding the square gives four
blocks, with the test field first in each key.

.. literalinclude:: ../../examples/mixed_heat.py
   :language: python

The exact rise is linear in x, so its mean is 5 K. The horizontal heat
flux is −20 W/m² everywhere, directed toward the cold edge. The script
checks both components at every node. This linear solution is representable
on the initial mesh. For curved profiles, repeat on finer meshes and compare
the quantity you intend to use.

Choose a basis and a coefficient
--------------------------------

* :class:`OptiFEM.MixedSpace` orders unknowns by field, then component,
  then node. Index the solution with ``fields.dofs(field="flux")`` to
  obtain an array with one row per node and one column per component.
* :meth:`OptiFEM.AffineElements.bilinear` integrates on linear triangles
  and tetrahedra. Use ``value`` and ``gradient`` for scalar fields, or
  ``vector``, ``divergence`` and ``curl`` for spatial vectors.
  A scalar coefficient multiplies a dot product. A tensor maps trial
  outputs to test outputs. For example, a 2D anisotropic diffusion term
  uses two gradients and a coefficient of shape (2, 2) or (cells, 2, 2).
  Complex coefficients are used as supplied.
* Supply your own integrated local blocks for other operators. For
  quadratic meshes use custom blocks or existing assembled operators.
  Local arrays have a cell axis followed by test and trial axes, each
  ordered by component then local node. Omitted blocks are zero.
* :meth:`OptiFEM.MixedSpace.load` integrates cellwise sources. For surface
  data use ``mesh.integral_weights(boundary=True, coefficient=flux_density)``
  with one weight per boundary facet. Add the resulting vector to the
  appropriate rows with the sign from your weak form.

For a load acting on the gradient of a scalar test function, integrate
the local test vectors first. For example, a uniform horizontal flux
density of 2 W/m² contributes the following term to a heat equation.

.. code-block:: python

   local = elements.linear(test="gradient", source=[2.0, 0.0])
   load = fields.assemble_load(blocks={"temperature": local})

The load represents the integral of the test gradient dotted with the
specified flux. Its sign depends on which side of the equation it enters.

These fields share the same nodal interpolation order. Check stability
for the chosen equations, especially for saddle-point problems. A nodal
curl term does not provide tangentially conforming edge degrees of freedom.
Use the :doc:`Maxwell solver <maxwell_3d>` for Nédélec elements.

Constraints and repeated solves
--------------------------------

For prescribed values and pairwise ties, write the full vector as
:math:`u=Pz+g`. Each tied degree of freedom depends on one free master.
For example, to impose a phase shift between paired nodes pass
``dofs=right``, ``masters=left`` and ``weights=np.exp(1j * phase)``.
Pair the nodes by their transverse coordinates first. Chained ties are
unsupported. A master index of −1 prescribes the offset directly.

The reduced equations are :math:`P^H A P z = P^H (b - A g)`.
Call ``system.solve(rhs=loads)`` with a vector or one column per load to
reuse the factors or preconditioner. Rebuild the system when the operator
or constraints change. See :doc:`systems` for iterative solver choices.

The full residual :math:`Au-b` includes reactions. The reported relative
residual uses its projection onto the free equations and the norm of the
reduced load. A zero reduced load uses the absolute norm. A small residual
checks the algebraic solve. Mesh convergence and physical balance need
separate checks.
