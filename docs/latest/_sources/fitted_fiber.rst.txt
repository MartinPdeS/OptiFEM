Fitting circular fiber boundaries
=================================

Use a radial error budget in metres for both the core interface and
the exterior. The mesh contains concentric rings of linear or quadratic
triangles with a shared edge on each interface segment.

.. code-block:: python

   import numpy as np
   from OptiFEM import solve_modes
   from OptiFEM.fitted_fiber import fitted_fiber_mesh

   fit = fitted_fiber_mesh(
       core_radius=4.1e-6,
       outer_radius=32.8e-6,
       max_deviation=1e-9,
       order=2,
       min_resolution=6,
       max_cells=10_000,
   )
   print(fit.resolution, fit.core_error_bound, fit.outer_error_bound)
   cladding = 1.444023621703261
   index = np.where(fit.core_cells, np.hypot(cladding, 0.14), cladding)
   indices, modes = solve_modes(
       space=fit.space, wavelength=1.55e-6, refractive_index=index, count=1
   )

The read-only Boolean array ``core_cells`` selects whole cells in
``fit.space``. Recompute this mask after remeshing. Set
``min_resolution`` to at least two radial intervals in the core.
The default is two. A larger minimum can resolve more field variation.
Both circles have eight segments per radial interval. Changing resolution
therefore refines the entire cross section. The default ``order=2``
fits the mid-edge nodes to each circle. Use ``order=1`` for chords.

How the tolerance works
-----------------------

For :math:`m` radial intervals, the normalized chord sagitta is
:math:`s = 2 \\sin^2(\\pi/(16m))`. The ideal maximum radial deviation
divided by radius is :math:`s` for chords and
:math:`1-\\sqrt{1-s^2/4}` for quadratic edges. Resolution increases until
both the error budget and a clearance check for staggered rings hold.
The radial gap between rings in the cladding must exceed twice the
sagitta at the larger radius. This can drive refinement for thin claddings.
The default triangle budget is 2,000,000. The planner checks the native
ring count and raises ``ValueError`` before construction if
``max_cells`` is insufficient. The budget counts triangles only.
Quadratic triangles require additional storage for nodes and operators.

After generation, the returned bounds use the actual nodes of every
edge on each circle. Write the edge position divided by radius as
:math:`p(t)=u+vt+wt^2` for :math:`-1\\le t\\le1`.
To bound :math:`|p(t)\\cdot p(t)-1|` by :math:`D`, group the quartic
term with part of the quadratic term using
:math:`|t^4-t^2|\\le1/4`. Add the absolute remaining coefficients
and a binary64 roundoff allowance. For chords the even terms attain
their extreme values at the midpoint or endpoints. The radial bound
in metres is :math:`RD/(1+\\sqrt{1-D})` for radius :math:`R`.
The fit fails explicitly for an excessive bound or a tolerance below
the roundoff allowance. These floating-point estimates apply to the
concentric fiber generator.

Geometry and mode convergence
-----------------------------

For the example above, varying the minimum resolution gives the following
results. The scalar LP01 reference index 1.4474905048822775 comes from
the infinite-cladding Bessel equation. The computed mode uses a finite
exterior, so its error also includes truncation of the cladding.

.. list-table::
   :header-rows: 1

   * - Core intervals
     - Triangles
     - Core bound (m)
     - Exterior bound (m)
     - Absolute index error
   * - 3
     - 408
     - 3.75e-11
     - 3.00e-10
     - 1.18e-6
   * - 6
     - 1,536
     - 2.35e-12
     - 1.88e-11
     - 1.00e-7
   * - 12
     - 5,952
     - 1.47e-13
     - 1.18e-12
     - 7.40e-9

All three fits meet the same 1 nm geometry requirement. Check convergence
of the intended observable separately. Reproduce the checks with
``python -m pytest tests/test_fitted_fiber.py``.
