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
short recurrence and can break down. Both support ``jacobi``,
``block_jacobi`` and ``block_lower``. Both block methods cache diagonal
factors. The lower sweep also applies the coupling from earlier blocks. Order unknowns by field before using it. The general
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

Matrix-free products use stored element matrices. For a positive definite
operator, ``operator.solve(rhs=load)`` uses Jacobi scaling by default.
Set ``preconditioner="none"`` for a comparison. The steady heat,
electrostatic and current solvers accept ``solve(matrix_free=True)`` on
the CPU. Use ``reuse=True`` for changing loads on a fixed operator.
For static linear tetrahedral elasticity use ``ElasticSolid`` with
``method="cg"`` for a matrix-free solve with a 3 by 3 block per free node.

For a positive definite scalar problem on nested linear meshes, construct
a hierarchy before computing the load on its finest space.

.. code-block:: python

   from OptiFEM import GeometricMultigrid, box_mesh

   coarse = box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
   hierarchy = GeometricMultigrid(coarse=coarse, levels=4, reaction=1)
   load = hierarchy.space.mass() @ np.ones(len(hierarchy.space.points))
   values = hierarchy.solve(rhs=load)
   np.testing.assert_allclose(values, 1, atol=1e-8)

Each V-cycle uses damped Jacobi smoothing and a cached coarse solve.
Supply a positive reaction or Robin term. This interface builds its own
hierarchy and does not impose essential boundary conditions.

Run ``python validation/scaling_targets.py`` from an installed checkout
to reproduce the scalar, bar and uniform waveguide workloads. The long
narrow guide keeps sparse fill small. A general scattering problem with
the same number of elements may require considerably more memory.

Custom weak forms
-----------------

``AffineElements(space=mesh)`` provides constant cell gradients on
linear simplices. Use ``tensor_stiffness`` for directional diffusion,
``advection`` for a first derivative and ``interface_mass`` for jumps
between cell labels. A custom local matrix has shape (cells, nodes per
cell, nodes per cell). Include quadrature weights before calling
``assemble(local=...)``. A nonsymmetric term generally rules out CG.


CPU and GPU execution
---------------------

The default is double-precision CPU execution with one worker. For real
symmetric positive definite matrices, try multiple independent source
columns in one solve. Set the worker limit from 1 to 64.

.. code-block:: python

    import numpy as np
    import OptiFEM as fem

    mesh = fem.box_mesh(size=(0.004, 0.003, 0.002), shape=(15, 13, 9))
    operator = mesh.assembly_plan(workers=4).assemble(diffusion=0.0004, reaction=20)
    loads = np.zeros((len(mesh.points), 4))
    loads[np.arange(4), np.arange(4)] = 1e-3  # W
    solver = operator.factorize(method="cg", backend="auto", workers=4)
    fluence = solver.solve(rhs=loads)  # W/m²
    print(solver.backend, solver.iterations, solver.relative_residuals)

For an Apple Silicon Mac install the optional **metal** extra and request
``backend="metal", precision="mixed"``. The MLX runtime compiles a Metal
kernel for compressed sparse row products. For NVIDIA hardware the
**cuda** extra installs CuPy for CUDA 12. For other CUDA versions install
the matching CuPy build separately. Use ``backend="cuda"`` for double
precision. Call ``fem.available_backends()`` to probe installed runtimes.

The GPU path supports assembled CG with Jacobi or no preconditioner.
The matrix stays resident across repeated calls. Mixed precision uses
FP32 corrections and FP64 accumulation and residual checks on the host.
The float32 option rounds the accumulated solution to FP32 and requires a
realistic tolerance such as 1e-5. The public arrays retain their usual
double dtype. Device solves check the global relative residual and the
per-row backward error against the requested tolerance. Neither bounds
the forward error for an ill-conditioned problem.

Automatic selection uses CPU below 100,000 unknowns. Above that size it
tries CUDA and then Metal if the selected precision allows it. This is a
heuristic. Benchmark your workload with ``validation/backends.py``.
Explicitly requested devices raise an error if unavailable. Direct,
complex, eigenmode and matrix-free methods remain on the CPU.

Use the same backend and precision options with
``DiffusionSolver(method="cg", ...)``. Thermal, electrostatic and DC solvers
accept them on ``solve`` and keep direct LU when the backend is omitted.


Stream many sources to disk
---------------------------

Use :meth:`~OptiFEM.LinearSolver.solve_into` when the operator fits in
memory and the full collection of fields does not. Allocate a separate
NumPy memory map for output. Record the completed column count from
the progress callback and reopen that map in update mode to resume
with identical loads and coefficients.
