Numerical verification
======================

Repeat the calculation at finer spacing and compare the observable you
will report. A mesh quality score and a small linear system residual
answer different questions.

Fiber benchmark
---------------

For the :doc:`step-index example <gallery/2D/mode_convergence>`, the scalar
LP01 reference is 1.447490505. It comes from matching the radial field
and its derivative across the core boundary. The independent root solve
in ``tests/test_physics.py`` uses SciPy Bessel functions.

Hold the wavelength and index profile fixed. First enlarge the outer
radius to check truncation. Then refine the core and cladding. On a
fixed polygon, adaptive subdivision can reduce the field error while
leaving the interface shape error unchanged. Compare with a fresh
quadratic mesh when the core curvature matters.

Slab benchmark
--------------

The :doc:`uniform slab <gallery/1D/slab_balance>` has a closed-form solution
because the lateral walls reflect and the illumination is uniform. Check
the center line against this solution. Independently, the integrated
weak equation gives

.. math::

   \int_\Omega \mu_a u\,dV + \int_{\partial\Omega} b u\,dA
   = \int_\Omega q\,dV + \int_{\partial\Omega} g\,dA.

Both sides have units of watts. The Robin source convention determines
how the boundary term relates to incident power. A coarse mesh can satisfy
this identity despite a large local fluence error.

Mesh benchmark
--------------

Run ``python validation/mesh_refinement.py`` from the checkout. The sample
volume is 500 mm³ and the exterior area is 400 mm². The absorber has
radius 0.65 mm. On the reference build, before optional smoothing, the
measured results were

.. list-table::
   :header-rows: 1

   * - Absorber target
     - Tetrahedra
     - Relative volume error
   * - Automatic
     - 61,660
     - 1.416%
   * - 0.10 mm
     - 82,042
     - 0.579%
   * - 0.05 mm
     - 221,770
     - 0.149%

These counts describe this geometry and spacing. Nearby interfaces and
the placement of nodes can change the number of cuts.

Vector waveguide benchmark
--------------------------

For a vacuum guide with metal walls and width :math:`a`, the TE10 index is
:math:`\sqrt{1-(\lambda/2a)^2}`. At 1.55 µm with a 2 µm by 1 µm cross
section the reference is 0.92186970. The
:doc:`executed example <gallery/2D/vector_waveguide>` uses two triangles
per rectangle and a relative eigenpair tolerance of 1e-8.

.. list-table::
   :header-rows: 1

   * - Triangles
     - Effective index
     - Absolute error
   * - 64
     - 0.92221934
     - 3.50 × 10⁻⁴
   * - 256
     - 0.92195697
     - 8.73 × 10⁻⁵
   * - 1024
     - 0.92189151
     - 2.18 × 10⁻⁵

Halving the spacing reduces the index error by about four in this test.
This checks a closed, homogeneous guide. Open boundaries, discontinuous
materials and near-degenerate modes need separate convergence tests.

Measure performance reproducibly
--------------------------------

Run ``python validation/solver_scaling.py > scaling.json`` or launch
the manual Solver benchmarks workflow. The script holds the physical
domain fixed, uses seeded loads and checks each result against LU.
It discards the first trial and records the 25th, 50th and 75th
percentiles of five more trials. Compare setup and solve separately.
Setup excludes mesh construction and sparse assembly. Matrix-free setup
constructs an element operator and its solve includes CG initialization.

The byte counts describe the same mesh, plan and assembled reference for
every method. To measure peak memory, isolate a single solver in a new
process without the reference factors. Compare runs on the same host
with the same thread settings. The workflow checks accuracy and archives
timings without imposing machine-specific speed thresholds.

Step-index vector comparison
----------------------------

With PyFiberModes and MomentRT installed, run ``python validation/compare.py``.
The SMF-28 model at 1550 nm has an HE11 reference index of 1.447483007.
The scalar LP01 reference above solves a different approximation. Comparing
the vector solution to LP01 would mix model and discretization errors.

For an outer radius of eight core radii and a perfectly conducting exterior,
the maximum absolute HE11 index error across the polarization pair fell
from 4.81 × 10⁻⁵ (408 triangles) to 1.82 × 10⁻⁵ (1080 triangles) and
9.50 × 10⁻⁶ (2072 triangles). Vary the outer radius separately before
using this setup for weakly confined modes.

Check a stretched coordinate
----------------------------

For the uniform metal guide, integrate the quadratic stretch analytically.
Each strip of thickness t and strength s adds an imaginary length
:math:`i s t/3`. Replacing the width in the TE10 formula with
:math:`a + 2 i s t/3` checks the sign and magnitude of the complex index.
At t = 0.25 µm and s = 1.2 the expected index is 0.92440681 + 0.01592346i.
The absolute error falls from 0.00223 to 0.000118 over the same three
meshes. This test checks the coordinate transformation. An open guide
still requires the :doc:`absorber convergence checks <vector>`.

Vector accuracy and cost
------------------------

Run ``python validation/vector_scaling.py`` with PyFiberModes installed
on macOS or Linux. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and
VECLIB_MAXIMUM_THREADS to one. Each row runs in a fresh process.
Times are medians of three calls after mesh or fiber setup, including
FEM assembly and factorization. Peak resident memory includes imports
and setup. These macOS arm64 results use CPython 3.13.7.

================= ========= ========== ========== ==============
Solver            Triangles Seconds    Peak MiB   Max HE11 error
================= ========= ========== ========== ==============
PyFiberModes      —         0.00000971 93.7       reference
OptiFEM order 1   408       0.0118     41.5       4.81e-5
OptiFEM order 1   1080      0.0388     49.5       1.82e-5
OptiFEM order 1   2072      0.102      63.0       9.49e-6
OptiFEM order 2   408       0.0904     64.1       2.35e-5
OptiFEM order 2   1080      0.396      123.9      8.44e-6
OptiFEM order 2   2072      1.032      232.9      4.31e-6
================= ========= ========== ========== ==============

The table uses the native Maxwell plan. The earlier Python assembly run
on the same 2072-triangle second-order case took 1.981 seconds and
268.1 MiB with the same index error to three significant figures.
These measurements describe complete solves on one host. The scripts
do not isolate assembly time or control other system load.

The reference repeats a single radial index query and may reuse cached
results. FEM computes both polarizations and their fields. The comparison
measures the cost of those different tasks. Straight edges still approximate
the circular interface at both orders. For the straight TE10 guide, order
two reduces absolute index error from 1.73e-6 to 1.18e-7 to 7.45e-9 on
4 × 2, 8 × 4 and 16 × 8 grids.

Leakage and polarization
------------------------

At 1550 nm the even TE slab test uses a 400 nm core of index 3.48,
two 200 nm barriers of index 1.44 and exterior index 3.48. Propagating
the even cosine solution across each barrier and matching the outgoing
logarithmic derivative gives an index of 3.1959995194 + 0.0022389743i.
The expected attenuation is 78833.64 dB/m. In
``tests/test_vector_accuracy.py``, varying x spacing, physical buffer,
absorber width and strength independently keeps the loss within 0.3%
for the tested settings. This tolerance applies to this strongly leaking
slab. Weak losses need separate convergence checks.

A second test splits the orthogonal TE10 and TE01 modes in a 2 µm
square guide with principal indices 1.50, 1.51 and 1.50. It checks both
indices against the conducting-wall formula, the dominant electric
components and the off-diagonal power overlap.

Curved HE11 elements
--------------------

The final section of ``validation/compare.py`` keeps field order two,
the same corner nodes and the same outer radius for each pair of meshes.
It compares the largest absolute effective index error across the two
polarizations with the PyFiberModes HE11 root 1.447483006982195.

========= ================ =================
Triangles Straight edges   Quadratic geometry
========= ================ =================
408       2.346e-5         2.290e-9
1080      8.441e-6         1.002e-8
2072      4.308e-6         4.191e-9
========= ================ =================

The curved errors are nonmonotone. The calculation changes both fitted
circles and retains a finite conducting wall. These values do not imply a
universal convergence order or accuracy guarantee.

Constant-curvature reference
----------------------------

For a vacuum guide 2 µm wide and 1 µm tall at 1550 nm with a 3 µm bend
radius and outward direction +x, the y-polarized field vanishes on the
two radial walls. The determinant of the cylindrical Bessel solutions
of order :math:`\nu` at 2 µm and 4 µm vanishes when
:math:`n_\mathrm{eff}=\nu/(k_0R)=0.9500727833169121`.
The second-order errors on 8 × 4, 16 × 8 and 32 × 16 grids were
9.98e-6, 6.41e-7 and 4.03e-8. This independent test checks the real
propagation constant for a metal guide. It does not validate weak
radiation losses of open bends.

Static and coupled references
-----------------------------

The :doc:`resistor <gallery/2D/joule_heat>` dissipates 50 W/m with
4 S/m conductivity and a 5 V drop across 2 µm. With 2 W/(m K) thermal
conductivity and a 1 µm path to the heat sink, the insulated face reaches
306.25 K. For a 300 K sink the maximum nodal values were

.. list-table::
   :header-rows: 1

   * - Rectangles
     - Linear triangles (K)
     - Quadratic triangles (K)
   * - 10 × 5
     - 306.337479
     - 306.250000
   * - 20 × 10
     - 306.276488
     - 306.250000
   * - 40 × 20
     - 306.257772
     - 306.250000

The sink power balances the source even on the coarsest grid. The
quadratic solution represents the exact parabola. The
:doc:`Pockels example <gallery/2D/pockels_sweep>` uses the perturbed yy
permittivity in the conducting TE10 dispersion law. On its 10 by 5 grid,
second-order vector modes agreed within 3.2 × 10⁻⁸ in effective index
over eleven voltages. These checks cover illustrative uniform media.


Mechanics, acoustics and magnetostatics
---------------------------------------

Run the :doc:`field benchmarks <gallery/3D/field_benchmarks>` to compare
a clamped bar with a uniaxial reference, a rigid duct with a standing wave,
and a current sheet with Ampère's law. The gallery computes the errors
during example execution. Each run reports the mesh size, wall time and
storage for mesh coordinates and connectivity only. Timing depends on
hardware and the latter excludes solver workspace.

.. autoclass:: OptiFEM.ElasticSolid
   :members: solve, modes, actuator

.. autofunction:: OptiFEM.acoustic_pressure

.. autofunction:: OptiFEM.magnetostatic_2d

Reduced transport and nonlinear optics
--------------------------------------

These interfaces isolate individual mechanisms. The duct solver assumes
fully developed flow. Carrier transport treats one species at a prescribed
potential. The scalar Kerr problem uses fixed optical power. The numerical
tests in ``tests/test_transport_models.py`` compare duct flow with a Fourier
series, recover Boltzmann equilibrium, and integrate the induced index
change over the waveguide cross section.

.. autofunction:: OptiFEM.duct_flow

.. autofunction:: OptiFEM.carrier_transport

.. autofunction:: OptiFEM.solve_kerr_mode


Thermal layout design
---------------------

The :doc:`conductive path study <gallery/2D/thermal_layout>` minimizes
the load-weighted temperature rise. A centered finite difference along
a volume-preserving direction checks the self-adjoint gradient on a graded
tetrahedral mesh in ``tests/test_design.py``.

.. autofunction:: OptiFEM.thermal_topology

Checking complex transmission
-----------------------------

Run ``python examples/verified_ports.py`` to track the largest absolute
change in complex S11 or S21 across a wavelength scan. The test stops
after two consecutive changes meet the requested tolerance. This preserves
phase information when power is almost constant. A higher-mode warning
prevents a passing result, even if the fundamental amplitude stabilizes.
At a port near cutoff, check the lead dimensions and use a multimode model.
For heterogeneous media supply a material callback that rebuilds the same
physical distribution on each mesh. Check alignment of interfaces separately.

For spectra without field images, use ``sweep_maxwell_3d(ports_only=True, ...)``.
The returned electric and magnetic fields are then None. A positive
``krylov_bytes`` budget caps basis and Hessenberg storage across concurrent
native iterative solves by reducing the restart length. A small restart
can slow or prevent convergence. Local operators, factors and other
temporary storage remain outside this budget. Use
``python validation/port_scaling.py`` on Linux or macOS for two fresh
processes that compare complex amplitudes, time and peak resident memory.

Measured ring spacing
---------------------

The validation report tests a local spacing model against Table 1 in
`Wang et al., Subwavelength grating devices in silicon photonics
<https://pure.strath.ac.uk/ws/portalfiles/portal/51467231/Wang_etal_SB_2016_Subwavelength_grating_devices_in_silicon_photonics.pdf#page=9>`_.
Calibrate the group index at 1550 nm with the 20 µm ring (7.3 nm spacing).
At fixed group index, the predicted spacings at radii of 15 and 25 µm are
9.733 and 5.840 nm, compared with measured values of 9.8 and 5.8 nm.
The 2% engineering threshold allows for rounding to 0.1 nm and modest
radius dependence. This is a within-study transfer test. It provides no
independent validation of Maxwell fields, absolute index, loss or Q.
The Studio filter uses different parameters.

Stopping on a sensor reading
----------------------------

Run ``python examples/goal_refinement.py`` to follow the mean temperature
rise in a sensor on an insulated block. The detector integrates the field
over the last quarter of the block. The source occupies the first quarter.

``solve_goal`` solves screened diffusion with positive reaction and zero
normal flux. It reuses the primal factorization for the adjoint, then
estimates error using a finer adjoint. The sum of absolute cell indicators
and two successive changes in the reading must each fall below the target.
A spatially constant exact solution can stop on the first level.

Choose Preview (5%), Standard (1%), High (0.1%), Research (0.01%) or pass
a relative fraction as ``accuracy``. Near zero, set ``absolute`` in the
reading's units. These are empirical stopping criteria. Geometry and
cellwise inputs are inherited, so a missed feature can remain invisible.
Check ``result["passed"]`` and ``result["reason"]`` before using the field.
The cell cap applies to accepted primal meshes. Budget extra memory for
the temporary enriched solve.

Verifying a free-space scatterer
--------------------------------

Run ``python examples/verified_scattering.py`` to test a 400 nm dielectric
cube at 1.5 µm. ``verify_scattering`` samples the supplied material at cell
centers in a box centered on the origin. Use two or more intervals across
each absorbing layer and leave the material unchanged as the box expands.

The three areas in each history row are scattering, absorption and
extinction in m². Two consecutive mesh changes must meet the relative
target plus any absolute allowance. The solver also checks the residual
and the mismatch between extinction and scattering plus absorption.
It then doubles angular resolution, thickens the absorber and increases
the physical domain in separate solves. The returned field belongs to
the final baseline mesh. A budget stop leaves ``passed`` false.
Inspect the sampled geometry separately for unresolved thin features.

Choosing a refinement budget
-----------------------------

Pass ``stop_when_stable=True`` to ``guide.verify`` with a sequence of
increasing resolutions. Two consecutive mesh comparisons must meet the
requested index, residual, overlap and optional loss tolerances. The
enabled boundary and order checks still run. Inspect the returned
``converged`` flag before using the branch.

For a conforming linear tetrahedral snapshot use
``refined, parent, edges = mesh.refine(marked=mesh.mark(residual=r, adjoint=z))``.
Supply a separate adjoint error estimate for the actual measurement.
Transfer cell values with ``values[parent]`` and append
``nodal[edges].mean(axis=1)`` to a linear nodal field. Rebuild the space
with ``from_tetrahedra(mesh=refined, check_topology=True)``.
Bisection preserves planar interfaces and cannot recover lost curvature.

For feedback problems ``CoupledSystem.solve(method="anderson", initial=fields)``
uses five recent differences to accelerate simultaneous block updates.
The original per-field stopping tests remain in force. Reduce relaxation
if extrapolation leaves the physical range. For laminar flow,
``streamline=True`` adds momentum stabilization to the pressure-stabilized
formulation. Check mesh sensitivity at your actual flow speed.

Feedback across scales
----------------------

For large feedback loops choose ``method="newton_krylov"``. Each inner
iteration uses two response evaluations to approximate a Jacobian action.
Responses must be deterministic and valid at perturbed states. The solver
keeps up to 24 Krylov directions plus one work direction and backtracks
when the scaled defect fails to decrease. There is no dense global Jacobian.

For example, if the only outputs are temperature in K and displacement
in m, use ``atol={"temperature": 0.001, "displacement": 1e-10}`` and
``rtol=1e-7``. Each field must satisfy its own absolute plus relative
threshold. Both controls accept a scalar or a complete field mapping.
Check conservation and discretization error separately.

Repeated load benchmark
-----------------------

Run ``python validation/schwarz_scaling.py`` with one BLAS and OpenMP
thread. Each configuration runs in a fresh process. Compare assembly,
factor setup, three warm solve times and peak process memory. The final
four-load batch uses two independent loads and two combinations. Pass
load columns to ``SchwarzSolver.solve(rhs=loads)`` to reuse up to six
solution directions, or supply matching initial columns to skip recycling.
Check each column's true relative residual and manufactured solution error.

CAD interfaces
--------------

Use ``cad.clearances(regions=regions, cutoff=distance)`` before fragmentation.
Distances and closest points use CAD units. Zero distance alone cannot
establish a bonded face. Pass ``gap_intervals=3, local_gaps=True`` to
``checked_cad_mesh`` to concentrate sizing near opposing surfaces.
Inspect the generated mesh to confirm actual resolution. For an existing
linear tetrahedral mesh, ``mesh.refine_interfaces(targets={(0, 1): 2e-6},
max_cells=75000, rounds=8)`` targets shared edges of regions 0 and 1
in metres. This preserves the existing planar approximation.

Independent network checks
--------------------------

Run ``python validation/port_network.py`` to reproduce a JSON report for
a matched TEM guide and a conducting two-mode guide. The latter compares
propagation constants against rectangular-guide theory on three meshes.
For width 1.2 µm, height 0.4 µm and wavelength 1 µm, the maximum relative
error of the first two propagation constants fell from 0.375% to 0.154%
to 0.0842% in the reference run. Repeat on the actual device geometry.

For a reciprocal network in consistently phased, power-normalized bases,
compare the matrix to its transpose. The largest squared singular value
measures the worst outgoing power for any unit-power coherent launch.
Only require every squared singular value to equal one when the device
is lossless and every power-carrying channel is included.

Scalar extrapolation
--------------------

Use ``refinement_estimate`` on four or more uniform grids with the same
refinement ratio. For a manufactured second-order sequence, the
following recovers the limit 3 from four scalar samples.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   spacing = np.array([1, 0.5, 0.25, 0.125]) * 1e-6
   values = 3 - (spacing / 1e-6)**2
   print(fem.refinement_estimate(spacings=spacing, values=values))

The estimator withholds extrapolation when changes oscillate, stagnate
or have unstable observed order. It assumes an asymptotic power law and
cannot detect a bias shared by all grids. Adaptive studies in Studio
continue to report measured changes separately.

Manufactured boundary problems
------------------------------

Run ``python validation/report.py`` to generate ``build/validation/index.html``
and ``report.json``. The tag benchmark workflow uploads the report. The
screened Poisson study adds 100 manufactured problems in one equation
family. It is separate from the existing 100 parameter checks.

On a 1 m by 0.8 m rectangle, take the product of one sine or cosine in
each coordinate with mode numbers 1 through 5. A sine has homogeneous
Dirichlet data on the pair of normal faces. A cosine has zero flux.
The source is the exact product times
:math:`1 + (i\pi)^2 + (j\pi/0.8)^2` in SI units. Each of four
boundary combinations reuses one factorization for 25 loads.
The code interpolates the continuous source at mesh nodes and
integrates against the consistent mass matrix.

The weighted nodal relative error must fall below 5% on the finest
grid and the last observed order must exceed or equal 1.5. This
allows a margin around the expected second-order regime. The reduced
linear residual must remain below 1e-8. These gates assess the numerical
method on smooth solutions. They provide no experimental uncertainty
estimate. In a local run the worst errors at 32, 64 and 128 intervals
were 41.83%, 10.47% and 2.62%. The pure Neumann high-frequency forcing
is particularly sensitive to interpolation of the source mean.
