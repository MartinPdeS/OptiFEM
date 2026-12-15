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
