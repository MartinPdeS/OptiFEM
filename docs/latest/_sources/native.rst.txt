Native engine
=============

The C++17 library uses Eigen for sparse assembly and symmetric LDLᵀ
factorization. For scalar modes, Spectra applies the generalized shift-invert method to
interior nodes. The spectral shift is the largest squared material index.
Ring meshes connect successive angular edges, so material interfaces
remain element boundaries. Cell ordering can differ from older SciPy
triangulations. Recompute material labels on a newly generated mesh.

OptiFEM's matrix methods return a native sparse operator. Use
``matrix.to_scipy()`` for optional SciPy CSR interoperability. NumPy views
of mesh data are read-only and keep their native owner alive.

Coupled fields and repeated solves
----------------------------------

Use ``SparseMatrix.from_coo`` to sum local element contributions with
repeated node indices. For fields on the same nodes, assemble the blocks
in field order. Each load vector follows the same order as the block rows.

.. code-block:: python

   import numpy as np
   import OptiFEM

   space = OptiFEM.box_mesh(size=(1e-3, 1e-3, 1e-3), shape=(3, 3, 3))
   mass = space.mass()
   coupling = mass * 0.25
   system = OptiFEM.SparseMatrix.from_blocks(
       blocks=[[mass, coupling], [coupling, mass]],
   )
   factors = system.factorize()
   load = mass @ np.ones(len(space.points))
   first = factors.solve(rhs=np.concatenate((load, 0 * load)))
   second = factors.solve(rhs=np.concatenate((0 * load, load)))

The factors own their storage. Reuse them while the matrix stays fixed.
Changing the coefficients or mesh requires a new factorization.

Build without Python
--------------------

Use CMake 3.21 or newer and a C++17 compiler. The source distribution
includes both pinned header archives. No system Eigen installation or
Python interpreter is required for these steps.

.. code-block:: console

   cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
   cmake --build build/native --config Release --parallel 2
   ctest --test-dir build/native -C Release --output-on-failure

For an application with a sibling OptiFEM checkout, add these lines
after creating your executable target.

.. code-block:: cmake

   add_subdirectory(../OptiFEM optifem-build)
   target_link_libraries(my_solver PRIVATE OptiFEM::optifem)

A C++ ``Space`` owns its arrays. Copy a returned reference if you need the
data after destroying the space. The native diffusion solver owns its
factors or preconditioner and load maps. A refined mesh is a separate object, and the
old solver still acts on the old geometry.

Standalone C++ example
----------------------

.. literalinclude:: ../../tests/native.cpp
   :language: cpp


Complex matrices and sparse solves
----------------------------------

Passing a complex scalar or coefficient array to ``mass``, ``stiffness``
or ``boundary_mass`` produces a complex128 sparse matrix. Real inputs
default to float64. In C++, use ``Space::complex_mass``,
``Space::complex_stiffness`` and ``Space::complex_boundary_mass``.

Use ``matrix.solve(rhs=loads)`` or C++ ``solve_sparse`` for a nonsingular
square system. In Python, supply a nodal vector of shape ``(nodes,)``
or one column per load in ``(nodes, loads)``. Each call factors the matrix
once and returns the solution with the input shape. The result is complex
if either operand is complex.

Parallel assembly
-----------------

Set ``workers=4`` when assembling a matrix or setting up a diffusion
or mode solve. The default is one worker. Values from 1 through 64
set an upper limit, and small meshes can use fewer threads. Workers own
separate columns and accumulate contributions in the same element order
as serial assembly. Native CPU diffusion CG also distributes independent
source columns among workers. A single column uses one CG worker.
Each worker owns its search directions and writes its own solution and
diagnostic entries. The operator and preconditioner are shared read-only.
All workers join before a failure propagates to Python.

Pass ``workers`` to ``FunctionSpace`` for geometry construction or
``sample_grid`` for evaluation on independent column tiles. Matrix-free
products parallelize across source columns. The vector wavelength sweep
runs independent problems concurrently and needs memory for one set of
factors per active wavelength.

The C++ ``AssemblyPlan`` borrows its space. Keep the space alive and
unchanged for the entire lifetime of the plan. Python retains the space
automatically. Each returned sparse matrix owns its own storage.

Use :doc:`gallery/extra/parallel_assembly` to time assembly on your machine.
When running several solves concurrently, account for the workers used
by each call.

Parallel Maxwell assembly
-------------------------

Pass ``assembly_workers=4`` to a vector solve or sweep to request up to
four native threads per assembly. The default is one. Sweep ``workers``
controls independent solves, each with its own local matrices and factors.
For example, two simultaneous solves with four assembly workers each can
use eight assembly threads. Small jobs use fewer threads. This setting
does not parallelize sparse factorization or the eigensolver.

The native plan precomputes the sparse structure and the ordered local
contributions to each global entry. Each assembly owns its packed element
matrices. Workers first evaluate disjoint cells and then reduce disjoint
global entries in a fixed cell order. This avoids shared accumulators
and preserves reproducibility. Reuse a :class:`OptiFEM.MaxwellSolver`
to amortize the setup and storage of the two sparsity patterns.

Run ``python validation/maxwell_assembly.py`` for a local benchmark.
On macOS arm64 with Python 3.13.7 and NumPy 2.2.6, a fitted fiber with
4160 triangles, order-two fields and 28961 unknowns gave the following
assembly times in milliseconds. Each row summarizes 12 warmed calls
with alternating trial order. The script compares both matrices with
the serial result. Timings include output allocation and exclude the
16 ms plan setup, factorization, eigensolve and field reconstruction.

======== ====== ====== ======
Workers  Q1     Median Q3
======== ====== ====== ======
1        81.00  81.42  81.90
2        42.86  43.41  44.41
4        24.02  24.32  25.24
8        20.98  21.71  22.91
======== ====== ====== ======

Steady scalar fields
--------------------

``Space::steady`` assembles scalar stiffness and Robin terms, integrates
volume and exterior loads with local mass row sums, eliminates prescribed
degrees of freedom and solves with sparse LU. The call borrows the mesh
for its duration. It returns independent nodal solutions, unconstrained
equation imbalances, physical cell gradients at reference barycenters,
cell means and mean squared gradients. The Python binding releases the
GIL during this calculation. Keep inputs fixed while solves are running.
