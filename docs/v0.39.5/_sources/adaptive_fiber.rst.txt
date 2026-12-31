Converging the scalar LP01 index
================================

For a circular, lossless step-index fiber, the infinite-cladding Bessel
solution provides an additional check on the finite-domain calculation.
This opt-in solver uses real, wavelength-specific refractive indices
and the scalar Helmholtz equation. All lengths are in metres. The core
index is the hypotenuse of the cladding index and numerical aperture.
The reference supports normalized frequency
:math:`1 \\le V = 2\\pi a\\,\\mathrm{NA}/\\lambda \\le 4`,
where :math:`a` is the core radius.

.. code-block:: python

   from OptiFEM.adaptive_fiber import solve_lp01_adaptive

   result = solve_lp01_adaptive(
       core_radius=4.1e-6,
       outer_radius=32.8e-6,
       wavelength=1.55e-6,
       aperture=0.14,
       cladding=1.444023621703261,
       max_deviation=1e-9,
       min_resolution=3,
       max_cells=10_000,
       max_iterations=3,
       consecutive=2,
       atol=2e-6,
   )
   for step in result.history:
       print(step.cells, step.effective_index, step.overlap, step.reference_error)
   if not result.converged:
       raise RuntimeError(result.message)
   print(result.history[-1].effective_index)

Each pass regenerates a :doc:`quadratic fiber mesh <fitted_fiber>`
with the same radial tolerance. The first mesh uses at least
``min_resolution`` intervals across the core radius. Later meshes double
the preceding resolution. This globally refines the cross section.
``max_cells`` applies to each mesh and ``max_iterations`` includes
the first solve. Factorization memory and time depend on the solver
and remain outside these budgets.

Identifying the same mode
-------------------------

The solver compares the two leading scalar modes with the analytic
nodeless core profile :math:`J_0(ur/a)`. The normalized core frequency
:math:`u` comes from the independent infinite-cladding index. The
absolute normalized inner product uses the consistent finite element
mass matrix restricted to the core. The strongest match must reach
``minimum_overlap`` (default 0.99) and have index strictly between
the material indices. The returned field sign aligns with the profile.
This criterion is specific to LP01 and does not resolve vector
polarizations or degenerate subspaces.

Stopping and diagnostics
------------------------

A comparison passes when both the absolute index change and the
absolute discrepancy from the reference are at most
``atol + rtol * reference_index``. The first solve establishes a
baseline. Two consecutive passes are required by default. Successive
differences alone cannot bound the discretization error. A small
index discrepancy also cannot establish the accuracy of local fields.

Inspect ``status``, ``message`` and ``history`` before using the field.
Only ``converged`` indicates success. Other states are
``target_not_reached``, ``budget_reached``, ``mesh_failed``,
``solver_failed`` and ``mode_unresolved``. Invalid input raises
``ValueError``. The last solved ``fit`` and ``field`` remain available
for diagnosis, or are both ``None`` before a successful solve.

Independent checks
------------------

At the settings above the three meshes contain 408, 1,536 and 5,952
triangles. Repeating the runs with fixed indices at three wavelengths
gave these results. The tests independently solve the dispersion
equation with SciPy Bessel functions and a bracketed root finder.

.. list-table::
   :header-rows: 1

   * - Wavelength (nm)
     - Final index
     - Last absolute change
     - Absolute reference discrepancy
   * - 1310
     - 1.4481403072
     - 1.11e-7
     - 8.90e-9
   * - 1550
     - 1.4474904975
     - 9.30e-8
     - 7.40e-9
   * - 1650
     - 1.4472295224
     - 8.66e-8
     - 6.87e-9

With only 9 µm exterior radius at 1550 nm the last change fell to
8.80e-8 while the discrepancy remained 5.13e-5. The solver returned
``target_not_reached``. Increase the exterior radius to investigate
domain truncation before spending the budget on further refinement.
Run ``python -m pytest tests/test_adaptive_fiber.py`` to reproduce
the checks.
