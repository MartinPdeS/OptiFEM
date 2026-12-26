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

Layered heat and high-contrast silicon
--------------------------------------

Run ``python validation/accuracy_scaling.py`` to measure both problems in
fresh processes. The release benchmark workflow also builds the full
HTML report with these measurements and its machine-readable records.
Download the verification artifact from the
`benchmark runs <https://github.com/MartinPdeS/OptiFEM/actions/workflows/benchmark.yml>`_.
A failed accuracy threshold fails the benchmark job. Time and memory are
observations, with no speed threshold.

This local development run used macOS arm64, Python 3.13.7 and NumPy 2.2.6.
Elapsed time covers one solve, excluding mesh generation. Peak RSS includes
the interpreter and input arrays. The two solvers use different representations.

.. list-table::
   :header-rows: 1

   * - Case
     - Elements
     - Maximum absolute error
     - Observed order
     - Seconds
     - Peak MiB
   * - Heat
     - 196,608
     - 1.539e-4 K
     - —
     - 0.0037
     - 37
   * - Heat
     - 1,572,864
     - 3.849e-5 K
     - 2.00
     - 0.0104
     - 53
   * - Heat
     - 12,582,912
     - 9.624e-6 K
     - 2.00
     - 0.0784
     - 116
   * - TE0
     - 192
     - 1.187e-5
     - —
     - 0.0218
     - 46
   * - TE0
     - 768
     - 7.661e-7
     - 3.95
     - 0.0675
     - 66
   * - TE0
     - 3,072
     - 4.833e-8
     - 3.99
     - 0.3250
     - 176

The heat benchmark prescribes the exact temperature rise on all six
faces of a unit cube. It uses sinusoidal transverse forcing with a
piecewise quadratic axial profile and a tenfold conductivity jump at
mid-height. The interface flux vanishes there. The counts correspond
to six linear tetrahedra per Cartesian cell. Fast diagonalization avoids
storing them. These figures apply only to uniform grid boxes with planar
layers and prescribed boundary values. The test suite also compares
nonuniform loads and nonzero interface flux against assembled P1 systems.

The TE0 benchmark solves a 400 nm silicon slab (index 3.48) with 1 µm of
silica (index 1.44) on each side and conducting walls. At 1.55 µm vacuum
wavelength the reference comes from matching the even core mode to the
cladding solution that vanishes at the walls. The error is absolute
effective index error. Both axes are refined together. This does not
test open boundaries or loss. The order floors of 1.9 and 3.2 screen
for loss of expected second and fourth order convergence on these
particular smooth or interface-aligned problems.

Example of a layered thermal solve
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import numpy as np
   from OptiFEM import BoxPoisson

   solver = BoxPoisson(size=(2e-3, 1e-3, 1e-3), shape=(65, 33, 33))
   conductivity = np.repeat([1.4, 150.0], 16)  # W/(m K)
   temperature = solver.solve_layers(source=1e8, coefficients=conductivity, boundary=293.15)
   print("Peak temperature (K)", temperature.max())

Explicit mesh workload results
------------------------------

Run ``python validation/scaling_targets.py --large`` to reproduce the six
cases below. The release benchmark workflow runs these cases and records
the console output. On the same macOS system, one run used a cumulative
peak of 2,289 MiB. The times below exclude mesh generation and include
the elasticity solver setup. They vary with system load. Only the
accuracy checks determine acceptance.

.. list-table::
   :header-rows: 1

   * - Case
     - Elements
     - Solve (s)
     - Error
     - Acceptance
   * - Linear temperature
     - 1,053,696 tetrahedra
     - 1.65
     - 1.90e-10 K
     - 1e-6 K
   * - Linear potential
     - 1,053,696 tetrahedra
     - 1.63
     - 1.90e-10 V
     - 1e-6 V
   * - Elastic bar
     - 511,104 tetrahedra
     - 4.57
     - 5.56e-14 m
     - 1e-8 m
   * - TEM transmission
     - 250,080 tetrahedra
     - 2.52
     - 3.21e-5
     - 2e-4
   * - Square duct flow rate
     - 500,000 triangles
     - 0.96
     - 1.30e-5 relative
     - 3e-5 relative
   * - Scalar optical index
     - 250,000 triangles
     - 0.56
     - 1.42e-6
     - 5e-6

The first three problems have affine exact solutions. Their errors test
assembly, boundary conditions and iterative solution. The slender TEM
guide has only five nodes along each transverse direction, reducing
factorization fill. Transmission is compared with unit complex amplitude
after one wavelength, with zero reflection. The square duct uses a fully
developed axial solution on the cross section, compared with an odd Fourier
series. The last case uses a scalar rectangular Dirichlet eigenmode.
These cases do not establish the same capacity for general scattering,
transient 3D flow or vector eigenproblems. The limits are regression
screens for these fixed configurations. They are not design tolerances.

Restarting a distributed solve
-------------------------------

Pass ``checkpoint="job-a"`` and ``interval=50`` to ``distributed_cg``.
Every rank writes its own atomic snapshot. Pass ``initial="job-a"``
on restart with the same partition. The solver reconciles duplicate
interface values and recomputes the true residual. A restart is a
warm start, so iteration counts can change. Keep a directory per study.
The optional ``monitor`` receives iteration and relative_residual on all
ranks. Run ``mpiexec -n 2 python validation/distributed.py`` to exercise
a forced interruption and restart.

For ``SweepDataset.run``, supply ``memory_bytes`` per rank and ``case_bytes``
per active solve to limit concurrency. Use conservative measured peaks.
The optional thread-safe monitor receives index, seconds and output_bytes.
The budget controls scheduling and cannot prevent a solver from exceeding
its estimate. Steady scalar solvers accept ``backend="auto", precision="auto"``
to select mixed precision on compatible accelerators and double precision
on the CPU. Failed mixed iterations can retry with CPU double precision.

After local linear mesh refinement, use ``solver.solve(backend="cpu",
previous=field)`` on the new steady heat, voltage or current solver.
The previous field supplies a barycentric initial guess. Reset materials
and boundary data on the new mesh. The solver recomputes the residual
with the new operator. This transfer cannot extrapolate outside the old
domain and does not transfer integrated loads.
