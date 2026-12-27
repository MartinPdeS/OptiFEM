Adaptive steady conduction
==========================

Use ``solve_thermal_adaptive`` for linear triangles or tetrahedra with
prescribed temperatures on every exterior facet. Supply the initial
conductivity in W/(m K) and signed volumetric heat source in W/m³.
Each may be a scalar or one value per cell. Every child inherits the
material and source density of its parent. The solver recomputes exterior
nodes and evaluates the wall temperature in kelvin at their new coordinates
in metres. A scalar wall value is also supported.

The default assumes a trusted conforming mesh. **Set intersections=True
for imported or untrusted meshes** to test for remote overlap and
nonconforming contacts before the first solve. Each refinement checks
local incidence, coordinates, Jacobians and total area or volume.
Bisecting existing facets preserves their planar geometry. Check the
initial domain against the intended physical geometry separately.

.. code-block:: python

   import OptiFEM as fem
   from OptiFEM.adaptive_thermal import solve_thermal_adaptive

   def temperature(x):
       return 300 + (x * (1 - x)).sum(axis=1)

   result = solve_thermal_adaptive(
       mesh=fem.rectangle_mesh(size=(1, 1), shape=(3, 3)),
       conductivity=1,
       source=4,
       wall_temperature=temperature,
       quantity="mean",
       reference=300 + 1 / 3,
       atol=0.01,
       max_iterations=13,
       max_cells=15000,
       intersections=True,
   )
   for step in result.history:
       print(step.cells, step.mean, step.indicator, step.heat_removed)
   if not result.converged:
       raise RuntimeError(result.message)
   mesh = result.field.space
   temperature_K = result.field.temperature
   power_W_per_m = result.source @ mesh.measures

Reading the stopping test
-------------------------

Choose ``quantity="mean"`` for the integrated temperature divided by
area or volume, or ``"peak"`` for the largest nodal value. Starting
with the second solve, a pass requires all of the following.

* The absolute change from the previous solve is at most ``atol`` in
  kelvin plus ``rtol`` times the current temperature in kelvin.
* If an independent ``reference`` is supplied, the absolute discrepancy
  must also meet that tolerance.
* The square root of the sum of the :doc:`cell residual scores
  <thermal_refinement>` has fallen to at most ``indicator_ratio``
  (default 0.5) times its initial value.

By default, two consecutive passes are required. The indicator includes
heat sources and interior flux jumps. Its units are the square root of
W K in 3D or W K/m in 2D. Neither its reduction nor small changes in
temperature guarantee the physical error. Boundary data interpolation,
geometric error and unresolved variations of a cellwise load are outside
the indicator. Peaks near singularities can remain mesh dependent.
Use an absolute tolerance for small rises over a large ambient temperature.

The history includes the source integral, net heat removed by wall
reactions and maximum free-node imbalance in W (W/m in a planar section).
Agreement of heat input and removal checks conservation only.
The marking fraction defaults to 0.5 of the squared scores. The number
of marked parents excludes any extra splits needed for conformity.

Limits and failures
-------------------

``max_iterations`` counts solves, including the first. ``max_cells``
and ``max_nodes`` limit mesh sizes. The marker predicts conformity
splits and counts new midpoints before allocating the next mesh.
It may reduce the number of marked cells to meet either limit.
If no conforming split fits, the loop stops. These limits do not
cap solver memory, temporary work arrays or wall time.

Only status ``converged`` indicates that the stopping test passed.
Other outcomes are ``target_not_reached``, ``budget_reached``,
``solver_failed``, ``refinement_failed`` or ``stagnated``.
A zero residual before enough comparisons produces stagnation, even for
an exactly representable solution. Invalid input raises an exception.
Inspect ``message`` and ``history`` on failure. The field and matching
source densities are absent until an iteration completes.

Manufactured solution
---------------------

On a unit square or cube in metres, take temperature in kelvin as
:math:`300 + \\sum_i x_i(1-x_i)` with numeric coordinates in metres.
The source is twice the dimension in W/m³ for unit conductivity.
The exact mean is 300 plus the dimension divided by six. The example
above and its 3D counterpart gave the following results with a 0.01 K
absolute tolerance. Small differences in ranking tied scores can change
the cell counts.

.. list-table::
   :header-rows: 1

   * - Domain
     - Initial cells
     - Final cells
     - Solves
     - Initial mean error (K)
     - Final mean error (K)
   * - Square
     - 18
     - 142
     - 6
     - 0.03704
     - 0.00623
   * - Cube
     - 162
     - 8,636
     - 9
     - 0.05556
     - 0.00314

Run ``python -m pytest tests/test_adaptive_thermal.py`` to reproduce
the cases, including discontinuous conductivity and load transfer.
