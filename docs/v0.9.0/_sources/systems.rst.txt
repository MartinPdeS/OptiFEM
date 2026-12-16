Choosing a linear solver
========================

First identify what changes between solves. A new light source changes
the load. Absorption changes matrix values. Refinement changes connectivity.

.. list-table::
   :header-rows: 1
   :widths: 32 33 35

   * - Problem
     - Start with
     - Reuse
   * - Same medium, many sources
     - ``DiffusionSolver`` or sparse LU
     - One factorization for all source columns
   * - Real symmetric positive definite system
     - LDLT or conjugate gradients (CG)
     - LDLT ordering for a fixed pattern, or a previous field for CG
   * - General complex system
     - LU for a reference, then GMRES or BiCGSTAB
     - Fixed factors or preconditioner while the operator is unchanged
   * - Memory limited, real positive definite system
     - ``matrix_free`` with CG
     - Element arrays without storing a global matrix

Automatic selection leaves general systems on LU. Setting
``positive_definite=True`` with ``method="auto"`` selects CG for a real
matrix. Supply that assertion only when the model guarantees it. Pure
diffusion with reflecting walls and zero absorption has a constant
nullspace and needs an additional constraint.

Change the material
-------------------

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   mesh = fem.box_mesh(size=(0.004,)*3, shape=(9,)*3)
   plan = mesh.assembly_plan(workers=2)
   matrix = plan.assemble(diffusion=3e-4, reaction=20, boundary=0.5)
   load = mesh.mass() @ np.ones(len(mesh.points))  # uniform 1 W/m³
   factors = matrix.factorize(method="ldlt")
   first = factors.solve(rhs=load)
   changed = plan.assemble(diffusion=3e-4, reaction=21, boundary=0.5)
   factors.refactor(matrix=changed)
   second = factors.solve(rhs=load)
   print(first.max(), second.max())  # W/m²

The plan includes structural zeros so changing a coefficient through
zero preserves the pattern. Each call creates an independent matrix.
Rebuild the plan after remeshing. See the
:doc:`absorption scan <gallery/extra/repeated_systems>` for a full profile.

Control iterative error
-----------------------

.. code-block:: python

   solver = changed.factorize(method="cg", preconditioner="amg", rtol=1e-9)
   approximate = solver.solve(rhs=load, initial=first)
   print(solver.iterations, solver.relative_residuals)
   print(np.linalg.norm(approximate - second) / np.linalg.norm(second))

Jacobi scales each row. Incomplete Cholesky approximates the factors.
The aggregation multigrid option (``amg``) pairs connected nodes and
corrects the residual on coarser levels. Compare setup plus solve time
on your own mesh. A lower iteration count may cost more per iteration.

GMRES stores a basis of up to ``restart`` directions. BiCGSTAB uses a
short recurrence and can break down. Both support ``jacobi`` and
``block_jacobi``. The latter factors ``blocks`` equally sized contiguous
diagonal blocks. Order unknowns by field before using it. The general
Krylov iterations use NumPy with native sparse operations.

Budget memory
-------------

``mesh.element_bytes`` counts cached element arrays. A symmetric
ten-node tetrahedron needs 55 independent entries per local matrix.
``matrix.storage_bytes`` counts compressed sparse storage and
``plan.storage_bytes`` counts the extra assembly cache. Neither measures
process memory or LU fill-in. For a single application try

.. code-block:: python

   operator = mesh.matrix_free(diffusion=3e-4, reaction=21, boundary=0.5)
   print(np.linalg.norm(operator @ second - load) / np.linalg.norm(load))

Matrix-free products use stored element matrices. The current iterative
solve uses unpreconditioned CG. Compare convergence before switching a
large source scan to this path.

Custom weak forms
-----------------

``AffineElements(space=mesh)`` provides constant cell gradients on
linear simplices. Use ``tensor_stiffness`` for directional diffusion,
``advection`` for a first derivative and ``interface_mass`` for jumps
between cell labels. A custom local matrix has shape (cells, nodes per
cell, nodes per cell). Include quadrature weights before calling
``assemble(local=...)``. A nonsymmetric term generally rules out CG.
