Refining a closed annular resonance
===================================

Use this scalar model to study radial discretization of a lossless,
concentric annular cavity. It imposes zero field at both radial walls
and separates the angular dependence analytically. It excludes open
radiation, bus coupling, polarization, vertical confinement and loss.
Changing the walls changes the physical problem. The mesh convergence
test alone cannot certify a fabricated microring's resonance or Q.

.. code-block:: python

   from OptiFEM.ring_adaptation import solve_ring_adaptive

   result = solve_ring_adaptive(
       radii=[4.5e-6, 5.5e-6],
       indices=[2.1],
       azimuthal_order=40,
       radial_order=1,
       tolerance_nm=0.01,
   )
   for step in result.history:
       print(step.elements, step.wavelength_nm, step.change_nm, step.overlap)
   if not result.converged:
       raise RuntimeError(result.message)
   print(result.wavelength_nm)

Supply the two wall radii and all interior material interfaces in
increasing order in metres. Give one positive real index per interval.
For a layered ring, try radii of 4.5, 4.8, 5.2 and 5.5 µm and indices
of 1.44, 2.4 and 1.44. The radial order counts from one, in order of
decreasing wavelength for a fixed nonnegative azimuthal order.

Model and dispersion
--------------------

For angular factor :math:`e^{im\\theta}`, the weak form on the annulus is

.. math::

   \\int_a^b (r u'v' + m^2 u v/r)\\,dr =
   (2\\pi/\\lambda)^2 \\int_a^b r n(r,\\lambda)^2 u v\\,dr.

The solver uses continuous quadratic radial elements, eight-point
Gauss integration and a dense symmetric eigenproblem after Cholesky
reduction. Each material interface remains a node. The field uses unit
norm with weight :math:`\\rho\\,d\\rho`, where :math:`\\rho=r/b`.
The returned radii are in metres.

For dispersion, provide ``Material`` objects or functions accepting
vacuum wavelength in metres. Set ``bracket_nm`` in nanometres.
The branch must be continuous and each index divided by wavelength
must decrease over the bracket. The solver checks the endpoints and
bisection samples. A sampled check cannot establish monotonicity between
samples. Choose a bracket containing the resonance on every mesh.

.. code-block:: python

   dispersive = solve_ring_adaptive(
       radii=[4.5e-6, 5.5e-6],
       indices=[lambda wavelength: 2.1 - 1e5 * (wavelength - 1.55e-6)],
       azimuthal_order=40,
       tolerance_nm=0.01,
       bracket_nm=(1450, 1600),
   )

Tracking and stopping
---------------------

Each iteration doubles the number of intervals in each layer. The
previous quadratic field is evaluated at new quarter points. The
absolute radial overlap must reach ``minimum_overlap`` (default 0.99).
The relative gap to neighboring eigenvalues of the inverse pencil
at the sampled index must reach ``minimum_gap`` (default 1e-8).
This separates radial modes within the specified angular order.
The two opposite propagation directions have identical spectra.

By default two consecutive wavelength changes, including the sum of
the two dispersion defects, must fit within ``tolerance_nm``. A defect
is the difference between the trial wavelength and the eigenwavelength
at its material indices. Each must be below one percent of the target.
The algebraic residual is the norm of the equation imbalance divided
by the sum of the two side norms. A value above 1e-8 fails the solve.

The diagnostic ``estimate_nm`` divides the change by 15, assuming the
asymptotic fourth-order eigenvalue error of smooth piecewise quadratic
approximations under halving. It is an estimate only. A coarse initial
grid can miss significant field structure. Repeat with more initial
intervals for high radial orders and layers close to the axis.

The default ``max_dofs`` is 1,024 including both walls. The dense
solver also enforces a 2,048-node cap before allocation. Each matrix
takes quadratic storage and dense eigenanalysis takes cubic work.
Exhausting node or iteration budgets returns ``budget_reached`` or
``target_not_reached``. Inspect ``message`` on ``mode_unresolved``
or ``solver_failed``. Only ``converged`` indicates success.

Verification
------------

For the uniform example, the Bessel determinant
:math:`J_m(qa)Y_m(qb)-J_m(qb)Y_m(qa)` vanishes at
:math:`q=2\\pi n/\\lambda`. Its first positive root gives
1540.05216922 nm. The computed sequence was

.. list-table::
   :header-rows: 1

   * - Elements
     - Nodes
     - Wavelength (nm)
     - Absolute error (nm)
   * - 4
     - 9
     - 1539.93256157
     - 0.119608
   * - 8
     - 17
     - 1540.04395754
     - 0.008212
   * - 16
     - 33
     - 1540.05164500
     - 0.000524
   * - 32
     - 65
     - 1540.05213628
     - 0.000033

The dispersive example reached 1540.73182470 nm against the
self-consistent reference 1540.73185612 nm. Run
``python -m pytest tests/test_ring_adaptation.py`` for independent
Bessel roots, a three-layer field and derivative transfer calculation,
dispersion checks and failure cases.
