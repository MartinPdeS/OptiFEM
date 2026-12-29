Optical sizing across a wavelength sweep
=========================================

Plan a common rectangular grid from sampled material properties and
feature dimensions. The planner uses no trial triangle meshes. It
reports the initial node and triangle counts before the solver runs.
The scalar workflow uses real indices, linear triangles and zero-field
outer walls. A rectangular step-index slab illustrates the checks.

.. code-block:: python

   from OptiFEM import Waveguide
   from OptiFEM.optical_sizing import plan_optical_mesh, solve_optical_sweep

   guide = Waveguide(size=(2e-6, 1.5e-6), background=1.44)
   guide.add_rectangle(name="core", width=2e-6, height=0.5e-6, material=1.65)
   waves = [1.31e-6, 1.55e-6]
   plan = plan_optical_mesh(guide=guide, wavelengths=waves)
   print(plan.maximum_step, plan.triangles, plan.nodes)
   for scale in plan.scales:
       print(scale.material, scale.wavelength, scale.phase, scale.evanescent)

   result = solve_optical_sweep(
       guide=guide, wavelengths=waves, atol=1e-3, max_triangles=20000
   )
   for level in result.history:
       print(level.triangles, level.indices, level.changes, level.overlaps)
   if not result.converged:
       raise RuntimeError(result.message)

Sizing recommendations
----------------------

All lengths are in metres. For a passive scalar material with index
:math:`n+i\\kappa` at vacuum wavelength :math:`\\lambda`, each
``OpticalScale`` gives separate recommended maximum axis intervals.

* ``phase`` divides the local phase wavelength :math:`\\lambda/n`
  by ``phase_samples`` (default 8).
* ``attenuation`` divides the amplitude skin depth
  :math:`\\lambda/(2\\pi\\kappa)` by ``decay_samples`` (default 3).
  This is the distance for a factor of e in field amplitude, twice
  the corresponding intensity decay length. Lossy materials support
  sizing only. The scalar mode solver refuses any imaginary index.
* ``evanescent`` estimates the shortest dielectric decay length using
  the largest real part :math:`N` among materials at this wavelength.
  For lossless regions with :math:`n<N`, divide
  :math:`\\lambda/(2\\pi\\sqrt{N^2-n^2})` by ``decay_samples``.
  This assumes a dielectric guided mode with effective index at most
  :math:`N`. It cannot predict plasmonic confinement or leaky-mode loss.

An inapplicable recommendation is ``None``. All declared materials
including the background contribute to the global minimum. Sample
dispersion extrema explicitly. The planner cannot infer behavior
between wavelengths. For each axis, ``geometry`` divides the narrowest
projected interval between rectangular interfaces or walls by
``feature_intervals`` (default 2). The stricter optical or geometric
limit controls that axis. Projection can overresolve disjoint features.
These limits apply to coordinate intervals. Triangle diagonals can
be longer. The grid preserves each interface and uses uniform spacing
within each span. Curves and nonrectangular regions are excluded.

Convergence and scope
---------------------

Each iteration uses one mesh for every wavelength. Doubling both
interval counts quadruples the triangle count. The solver rejects a
level exceeding the triangle budget before generation. The budget
excludes factorization memory and storage for the wavelength samples.

At each wavelength the solver computes the two leading scalar modes.
It transfers the preceding fundamental field to the refined mesh
and compares mass-normalized overlaps. The new fundamental must match
more closely than the second mode, reach ``minimum_overlap`` (0.99)
and remain separated by at least ``minimum_gap`` (1e-8 in effective
index). Ambiguity returns ``mode_unresolved``. This check follows
the fundamental across mesh changes at each wavelength. It cannot
track crossings or degenerate subspaces across wavelengths.

Every wavelength must meet the absolute index change threshold
``atol + rtol * current_index`` for ``consecutive`` successive
comparisons (default 2). The initial mesh establishes a baseline.
Examine ``status`` and ``message`` before using the field columns
in input wavelength order. A budget or solve limit, mesh failure or
solver failure leaves ``converged`` false. The discrete changes provide
no rigorous error bound. Check exterior extent, guidance and vector
physics separately.

The slab above used 950, 3,800 and 15,200 triangles. The analytic
finite-box solution separates the horizontal sine mode and the
vertical even slab mode with zero wall values. Run
``python -m pytest tests/test_optical_sizing.py`` to reproduce the
comparison.

.. list-table::
   :header-rows: 1

   * - Wavelength (nm)
     - Reference index
     - Final index
     - Absolute error
   * - 1310
     - 1.48835941
     - 1.48829702
     - 6.24e-5
   * - 1550
     - 1.44378592
     - 1.44371506
     - 7.09e-5

Transferring power to a thermal grid
--------------------------------------

Run ``python examples/coupled_optothermal.py`` from the source checkout.
The example solves the two wavelengths independently. It integrates
squared linear fields exactly on triangles, collects the two integrals
on each :doc:`thermal quadrilateral <hybrid>` and normalizes to 10 W/m
of prescribed absorbed power. Both side walls are isothermal. The top
and bottom are insulated. Thermal conductivity is 1.4 W/(m K).

The example checks side reactions against the deposited power, applies a
uniform thermo-optic coefficient of 1e-5/K using the mean of the three
nodal temperature rises on each triangle and solves the mode once more.
On 15,200 triangles and 7,600 quadrilaterals the peak rise was 1.980 K
at 1310 nm and 1.959 K at 1550 nm. These are one-way estimates. The
calculation prescribes absorption and does not iterate thermal feedback.
Check thermal refinement and the domain extent before using a hot index.
