Stationary and transient PDEs
=============================

Use ``PDEProblem`` when a model already has assembled spatial and capacity
matrices. For example, an insulated sheet with a uniform initial temperature
rise and a linear loss rate of 1 per second has an exact exponential decay.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   mesh = fem.rectangle_mesh(size=(1, 1), shape=(5, 4))  # m
   mass = mesh.mass()
   # Thermal diffusivity 1 m²/s and loss rate 1/s
   problem = fem.PDEProblem(operator=mesh.stiffness() + mass, mass=mass)
   for state in problem.integrate(initial=1, times=np.linspace(0, 1, 33), theta=0.5):
       print(state.time, state.values.max())  # s, K
   np.testing.assert_allclose(state.values, np.exp(-1), rtol=1e-4)

See :doc:`gallery/2D/pulse_diffusion` for two localized heat sources
and a check of the stored energy.

Choosing a study
----------------

The model is :math:`M \dot u + K u + N(u,t) = f(t)`. Supply real constant
sparse matrices and assembled loads in the same order as the unknowns.
A scalar load broadcasts to each equation. For a distributed source,
integrate it against the test functions first.

* Use ``solve(initial=..., time=...)`` for a stationary solution at a fixed
  time. The capacity term drops out.
* Use ``integrate(initial=..., times=...)`` for backward Euler. This
  first-order method strongly damps rapid transients.
* Set ``theta=0.5`` for second-order Crank–Nicolson on smooth solutions.
  Large steps can produce oscillations near abrupt changes in the load.

The first time sets the initial condition. Each subsequent time yields one
state. Linear steps of equal length reuse the reduced solver. Prescribed
values are enforced at both endpoints, including their contribution to the
capacity term. The residual on prescribed rows gives the discrete reactions.
Crank–Nicolson reports the step balance with endpoint-averaged spatial terms.

Nonlinear reactions
-------------------

For a dimensionless concentration with cubic loss, use the row sums of
the mass matrix to lump the reaction at nodes. The example uses a unit
source and unit reaction coefficient in inverse seconds. The uniform
stationary concentration is one.

.. code-block:: python

   nodes = np.arange(len(mesh.points))
   weights = mass @ np.ones(len(nodes))

   def reaction(*, values, time):
       return weights * values**3

   def derivative(*, values, time):
       return fem.SparseMatrix.from_coo(
           size=len(nodes), rows=nodes, columns=nodes,
           values=3 * weights * values**2,
       )

   model = fem.PDEProblem(
       operator=mesh.stiffness(), mass=mass, load=weights,
       nonlinear=reaction, jacobian=derivative,
   )
   result = model.solve(initial=0.1)
   print(result.damping, result.norms)
   np.testing.assert_allclose(result.values, 1, atol=1e-8)

Return only the derivative of the nonlinear term. Newton corrections keep
prescribed values fixed and backtrack until the free residual decreases.
Scale mixed equations consistently. Set an absolute tolerance in assembled
residual units when a nearly steady solution makes relative accuracy
unattainable. A stalled search or exhausted iteration limit raises an error.
Time steps are user supplied. Check temporal and spatial convergence separately.

Coupled fields
--------------

For two contiguous fields of sizes ``n`` and ``m``, pass
``solver={"method": "gmres", "preconditioner": "block_jacobi", "blocks": [n, m]}``.
Give the widths before applying constraints. The solver drops fully fixed
fields, and uses unpreconditioned iteration if only one field remains.
Each retained diagonal block must be invertible for block Jacobi.
The block solves use sparse LU and can still be memory intensive.

API
---

.. autoclass:: OptiFEM.PDEProblem
   :members: solve, integrate

.. autoclass:: OptiFEM.PDEState

Nonlinear sources from expressions
----------------------------------

``reaction_diffusion`` assembles scalar diffusion and evaluates a
dimensionally checked reaction with a lumped nodal source. Use
dimensionless unknowns, rates in inverse seconds, t in seconds and
coordinates in metres. Constants have no units. Multiplication,
division, addition, subtraction and positive integer powers up to
eight are supported. Calls and attribute access are rejected.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   mesh = fem.rectangle_mesh(size=(1, 1), shape=(16, 16))
   model = fem.reaction_diffusion(mesh=mesh, diffusivity=0.02,
                                  reaction="k*u*(1-u)", rates={"k": 1})
   for state in model.integrate(initial=0.2, times=np.linspace(0, 1, 33), theta=0.5):
       print(state.time, state.values.mean())

For coupled systems, use ``reaction_system`` with a ``MixedSpace`` linear
operator and one expression per field in the same order. Expressions
can depend on each other. The solver differentiates each reaction with
respect to every unknown and inserts the diagonal nodal blocks into the
Newton matrix. Provide a mass matrix for transient problems. Divide by
a scale before passing dimensional data as a prescribed field.
