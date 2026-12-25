Solver scalability and benchmarks
=================================

Start with the quantity you want to improve. On the example below, two
frequency jobs nearly halved the sweep time and increased peak memory.
Element-by-element GMRES reduced peak memory at the cost of longer solves.
Both options are explicit.

Worked examples
---------------

* :doc:`Sweep a Bragg reflector in parallel <gallery/3D/bragg_scan>`.
* :doc:`Move a film and track reflection phase <gallery/3D/moving_film>`.
* :doc:`Check matrix-free Maxwell against LU <gallery/3D/lossy_window>`.
* :doc:`Reuse a multigrid hierarchy as cooling changes <gallery/2D/cooling_map>`.
* :doc:`Resume a sensor scan from disk <gallery/2D/sensor_archive>`.

Reproduce the measurements
--------------------------

From an installed development checkout, run these commands on an idle
machine. The first command uses a new process per case on Linux and macOS
to isolate peak resident set size (RSS). On other platforms it records
a null memory value. The CI references job uploads the JSON as
**solver-scalability**. Timings are observations, with no speed threshold
in the test suite.

.. code-block:: console

   python validation/scalability.py > scalability.json
   python validation/scalability.py --points 9 --repeats 7 > larger.json
   python validation/device_scaling.py

The default guide measures 0.2 × 0.2 × 1 m and contains 7 × 7 × 15
vertices and 3,024 linear tetrahedra. The vacuum wavelength is 1 m for
GMRES and spans 0.97 to 1.03 m for four independent direct solves.
The original timings used restart 80 and a relative residual tolerance of 10⁻⁸.
The current benchmark tightens this to 10⁻¹⁰ for comparing transmission
phase and includes auxiliary GMRES when SciPy is present. Geometry updates
alternate between two positions of one interior vertex. The timed section
excludes mesh creation and numerical comparisons. Peak RSS includes the
interpreter, mesh, initialization, outputs and all repetitions.
The JSON records cold time and quartiles after warm-up. It checks matching
quantities across each pair before printing.

Sample run on macOS arm64, Python 3.13.7, NumPy 2.2.6, Clang 17,
one native thread per job and five warm samples. Local builds include
the new solver paths. Results vary with hardware, OS and compiler.

.. list-table::
   :header-rows: 1

   * - Operation
     - Median ms
     - Q1–Q3 ms
     - Peak MiB
   * - NumPy edge numbering
     - 5.835
     - 5.834–5.876
     - 36.8
   * - Native edge numbering
     - 0.461
     - 0.377–0.505
     - 35.8
   * - Assembled GMRES
     - 333.7
     - 333.4–334.1
     - 53.7
   * - Element-by-element GMRES
     - 406.8
     - 404.0–408.4
     - 49.2
   * - Four frequencies, serial
     - 334.9
     - 334.3–337.0
     - 73.6
   * - Four frequencies, two jobs
     - 174.7
     - 174.6–175.3
     - 105.9
   * - Rebuild geometry plan
     - 4.137
     - 4.125–4.156
     - 44.0
   * - Update geometry plan
     - 0.103
     - 0.100–0.109
     - 44.2

The last two rows measure preparation alone. They exclude the electromagnetic
solve, which still needs new port traces and a new numerical solution.

Maxwell sweeps
--------------

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   mesh = fem.box_mesh(size=(0.2, 0.2, 1.0), shape=(7, 7, 15))
   wavelengths = np.linspace(0.97, 1.03, 4)  # m
   results = fem.sweep_maxwell_3d(
       mesh=mesh, wavelengths=wavelengths, jobs=2, workers=1,
       solver="matrix_free", restart=80, field_directory="guide-fields",
   )
   for wavelength, result in zip(wavelengths, results):
       print(wavelength, abs(result.s21)**2, result.residual)

The output directory must be new. Each file stores the two complex
centroid fields, shaped (2, tetrahedra, 3). The returned arrays are
read-only mappings. A frequency task owns its system, field and destination
file. Jobs share geometry and read-only blocks. A material callback must
be thread safe for concurrent jobs. Keep the product of jobs and native
workers within the available cores and set BLAS threads to one.

The matrix-free option skips the global sparse matrix. It retains local
element matrices, incidence lists, vertex patch inverses and the restarted
Arnoldi basis. Restart length and polynomial order can dominate memory.
Port and scattering problems both support this option. The solver checks
the true residual at restarts and raises if the requested tolerance is missed.

For coordinates that change between runs, prepare a cache once.

.. code-block:: python

   plan = fem.MaxwellGeometry(mesh=mesh)
   points = mesh.points.copy()
   node = np.argmin(np.linalg.norm(points - [0.1, 0.1, 0.5], axis=1))
   points[node, 0] += 0.001  # m
   moved = fem.FunctionSpace(points=points, cells=mesh.cells)
   plan.update(mesh=moved)
   print(plan.updated_cells)
   result = plan.sweep(wavelengths=wavelengths, jobs=2)

The cache stores real unit curl and mass blocks. Updates scan connectivity
and reintegrate only cells incident on moved nodes. Keep connectivity and
numbering fixed, preserve valid tetrahedra and the rectangular ports, and
create a fresh plan after remeshing. Calls on one plan serialize. Keep
material callbacks independent of the plan.

Parameter sweeps on disk
-------------------------

.. code-block:: python

   cases = [{"index": n} for n in (1.0, 1.1, 1.2)]
   dataset = fem.SweepDataset.create(directory="index-scan", cases=cases)

   def field(*, index):
       """Return electric phasors in V/m at a vacuum wavelength of 1 m."""
       return fem.solve_maxwell_3d(mesh=mesh, wavelength=1.0, permittivity=index**2).electric

   dataset.run(solve=field, jobs=2)
   reopened = fem.SweepDataset(directory="index-scan")
   print(reopened[1][:10])

The dataset writes numeric arrays with a temporary file and an atomic
hard link. Use a filesystem that supports hard links. Workers keep one
case at a time and publish under the global case number. After interruption
run the same callback on the reopened dataset. Existing files are skipped.
Keep model code, units and solver settings fixed. A changed model requires
a new directory. For distributed cases, create the dataset once on shared
storage and open it on each rank. Supply zero-based **rank** and world
size **ranks** to **run**. Finish all previous workers before resuming.

Multigrid and distributed scalar systems
----------------------------------------

For repeated scalar solves, reuse a geometric hierarchy after small
coefficient changes. Compare iteration counts when contrast increases.

.. code-block:: python

   coarse = fem.box_mesh(size=(1, 1, 1), shape=(4, 4, 4))
   hierarchy = fem.GeometricMultigrid(coarse=coarse, levels=3, reaction=1)
   load = hierarchy.space.integral_weights()
   first = hierarchy.solve(rhs=load)
   changed = hierarchy.space.matrix_free(reaction=1.1)
   second = hierarchy.solve(rhs=load, operator=changed, initial=first)
   print(hierarchy.iterations, np.max(abs(second - 1 / 1.1)))

The hierarchy supplies the symmetric V-cycle. The updated finest operator
determines the true residual. A single cycle is available through
**precondition(residual=...)**. This path requires a positive definite
scalar form on the same finest space.

With an MPI runtime and optional mpi4py, run the partitioned example.

.. code-block:: console

   mpiexec -n 1 python validation/distributed.py
   mpiexec -n 2 python validation/distributed.py
   mpiexec -n 4 python validation/distributed.py

The example holds 20,736 tetrahedra fixed. Each rank builds a disjoint
slab and supplies global vertex IDs and local load contributions.
**distributed_cg** discovers shared vertices, exchanges interface vectors,
counts each shared vertex once in global inner products and checks the
recomputed residual. It uses Jacobi preconditioning. Artificial boundaries
must contribute no surface terms. Partitioning and physical boundary
assignment belong to the caller. The distributed solver currently handles
real positive definite scalar forms without local Dirichlet elimination.

For Open MPI 5.0.8 on one host, median wall times across five warm
runs were 28.0, 17.2 and 12.6 ms for one, two and four ranks. Each sample
includes interface discovery and takes the slowest rank. Maximum absolute
error against the manufactured field was 1.22 × 10⁻¹¹. Multi-host network
costs are outside this measurement.

GPU selection
-------------

The device benchmark assembles 622,938 tetrahedra and solves six
manufactured right-hand sides with relative tolerance 10⁻¹⁰. On this
host the median of three warm solves was 474 ms for six CPU workers in
double precision and 665 ms for Metal mixed precision using MLX 0.33.0.
Both met the requested residual. These figures compare configurations
with different precision and include host-side correction checks.
Benchmark your device and batch sizes before choosing a backend.
The existing optional GPU paths apply to scalar assembled CG.

Homogeneous boxes
-----------------

Use ``BoxPoisson(size=lengths, shape=nodes)`` when a rectangular domain has
uniform spacing on each axis, a constant scalar coefficient and prescribed
values on every face. Supply side lengths in metres and node counts in
x, y, z order. Reuse the instance for new loads with
``solve(source=density, coefficient=k, boundary=300.0)``. For heat flow,
density is a nodal array in W/m³, conductivity is in W/(m K) and the
returned array is in K. The sine transform solves the uniform P1 interior
operator with lumped loading. It stores no tetrahedral connectivity.
Use the assembled or matrix-free FEM paths for heterogeneous materials.

Run the following from the engine checkout. The last command requires
the optional comparison packages and Gmsh.

.. code-block:: console

   mkdir -p build
   python validation/box_scaling.py
   python validation/scalability.py > build/scale.json
   python validation/report.py --benchmarks build/scale.json --ecosystem

The box benchmark reports the equivalent tetrahedron count, elapsed time,
process peak memory and peak absolute error for a manufactured solution.
The report in ``build/validation/index.html`` includes reference checks,
convergence data and comparisons. The PackLab case transfers a nonperiodic
sphere packing and compares volumes. This checks geometric fidelity only.
