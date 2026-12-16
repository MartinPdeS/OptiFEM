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
The absolute error falls from 0.00226 to 0.000116 over the same three
meshes. This test checks the coordinate transformation. An open guide
still requires the :doc:`absorber convergence checks <vector>`.
