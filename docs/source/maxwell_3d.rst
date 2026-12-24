Three-dimensional Maxwell studies
=================================

Start with a :doc:`thin film <gallery/3D/film_spectrum>` to check a
transmission spectrum against an exact result, or rotate the
:doc:`far field of a dielectric cube <gallery/3D/polarized_cube>` to see
how incident polarization changes the radiation pattern. Both use the
native complex solver and NumPy. The gallery uses Plotly for display.

Choose the experiment
---------------------

* :func:`OptiFEM.solve_maxwell_3d` excites a unit transverse electromagnetic
  (TEM) wave along +z. Use linear tetrahedra, perfectly conducting electric
  walls on the y faces and magnetic walls on the x faces. Supply uniform
  leads at both ports. The projections report the fundamental mode only.
* :func:`OptiFEM.sweep_maxwell_3d` reuses the geometry, edge numbering,
  curl, dielectric mass and port integrals of that fixture. At each vacuum
  wavenumber it combines these blocks, assembles a new sparse matrix and
  solves independently. Use impedance terminations.
  Pass ``field_directory="scan"`` to create a new directory and retain
  read-only memory maps of the electric and magnetic fields. Each
  wavelength writes one NumPy file with shape (2, tetrahedra, 3).
  Keep these files until the results have been released. The solve
  itself still needs working memory for one wavelength.
  For dispersion, supply a permittivity callback of vacuum wavelength
  in metres. Only the cell weights change, preserving the curl, mass
  and port integrals. For an output PML, use single-wavelength solves.
* :func:`OptiFEM.solve_scattering_3d` illuminates a passive inclusion
  with a plane wave. Keep the inclusion out of all six perfectly matched
  layers (PMLs). First- and second-order edge elements are available.
  The local second-order option enriches contrast regions and their shared
  entities. Check sensitivity to the absorber, mesh and angular quadrature
  separately.

Select a linear solver
----------------------

The :doc:`restart comparison <gallery/extra/maxwell_restarts>` shows the
true relative residual at the end of each cycle. All methods use the
same free degrees of freedom after boundary constraints.

.. list-table::
   :header-rows: 1

   * - Solver
     - Use
     - Cost
   * - ``direct``
     - Reference solution with complex sparse LU
     - Factor fill can dominate memory.
   * - ``iterative``
     - Restarted right-preconditioned GMRES
     - Stores one Arnoldi basis plus vertex patch inverses.
   * - ``fgmres``
     - Flexible GMRES with two patch corrections and direction-dependent damping
     - Stores another basis and applies the operator twice per inner step.
   * - ``auto``
     - LU below 10,000 unknowns, otherwise GMRES
     - Can retry LU after missed tolerance below 16,000 unknowns.

Each patch contains the free edge and face moments incident on a vertex.
An imaginary shift of 2.5% of each diagonal magnitude regularizes the
local inverses. The global matrix is unchanged. The ``workers`` limit
applies to element integration, patch kernels and sparse products.
Small operations run serially.

The default ``restart=140`` limits the Arnoldi directions per cycle.
A complex double basis with N unknowns and m steps needs about
16 N (m + 1) bytes. Reduce the restart length to save memory and watch
for slower convergence. The total step budget is ``max_iterations``.

Read the diagnostics
--------------------

``residual_history`` begins at 1 for a nonzero load. Each restart and
final solve records the Euclidean norm of the original residual divided
by the load norm. A zero load has history ``(0.0,)``. The final value
must meet ``rtol`` or the solver raises an exception. After automatic LU
fallback, ``iterations`` still counts the attempted GMRES steps.

A tight linear tolerance cannot resolve a poorly sampled optical phase.
In the film example the maximum power imbalance is below 0.005%, while
the maximum transmission error is about one percentage point. Refine the
mesh until the observable of interest stabilizes. Use
``python validation/maxwell_solve.py`` to measure complete solves locally.
