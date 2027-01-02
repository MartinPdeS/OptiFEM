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
     - Use the scattering and guide policies below
     - Can retry LU after missed tolerance below 16,000 unknowns.

For first-order scattering, ``plan_scattering_solver`` uses two-sweep
flexible GMRES between 4,096 and 15,999 free unknowns. For other
scattering systems and small guides, use LU below 10,000 unknowns
and restarted GMRES above. Automatic scattering can retry LU below
16,000 unknowns. Reserve memory for both solver paths. Run
``python validation/scattering_policy.py`` to compare methods and
worker counts against a fixed complex field with a 1e-8 residual target.

For TEM guides, ``OptiFEM.fullwave.plan_tem_solver`` checks the fitted mesh
before applying the small-system rule. For 8,000 to 40,000 tetrahedra on
at least 32 equal-population z planes with at most 100 vertices per plane
and no skipped layers, it selects auxiliary GMRES when SciPy is installed
and direct LU otherwise. Other guides above 16,000 tetrahedra use
matrix-free GMRES. Inspect the returned solver name and residual history.
Explicit solver choices take precedence.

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

Two independent launches
------------------------

For identical matched TEM leads, solve both directions to measure
reciprocity without assuming it. The two amplitudes are peak electric
fields in V/m. A phase difference of 90° gives a coherent superposition.

.. code-block:: python

   import OptiFEM as fem

   mesh = fem.box_mesh(size=(0.3e-6, 0.25e-6, 1e-6), shape=(5, 5, 17))
   network = fem.solve_tem_network(mesh=mesh, wavelength=1e-6)
   outgoing, electric, magnetic = network.excite(amplitudes=[1, 1j])
   print(outgoing)
   print(fem.verify_network(scattering=network.scattering, lossless=True))

Use the TE/TM port formulation for a guide with conducting sidewalls
and straight, lossless, simply connected ends. The cross-section can
contain multiple positive isotropic dielectrics. Keep it constant along
each lead. Loaded ports use hybrid edge and nodal modes. Channels are ordered by
decreasing propagation constant within each lead, lower plane first.
The incoming amplitudes are square roots of watts. The following
launches the first two modes with 0.5 W each.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   mesh = fem.box_mesh(size=(1.2e-6, 0.4e-6, 0.6e-6), shape=(9, 4, 7))
   guide = fem.MaxwellVolume(mesh=mesh, port_axis=2)
   ports = guide.ports(wavelength=1e-6)
   incoming = np.zeros(len(ports.beta), complex)
   incoming[:2] = np.array([1, 1j]) / np.sqrt(2)
   outgoing, edges = ports.excite(amplitudes=incoming)
   electric = guide.electric(values=edges)
   magnetic = guide.magnetic(values=edges, wavelength=1e-6)
   print(abs(outgoing)**2, ports.residuals)

Check that the intended modes propagate before exciting them. Eigenvectors
can change sign or rotate in degenerate subspaces. Compare powers across
mesh changes and match modal bases before interpreting phase changes.


From a device to a circuit
--------------------------

Run ``python examples/vector_cascade.py`` for a 960–1040 nm insert
study. ``optimize_volume_port`` optimizes regional relative permittivity
using the reciprocal full-vector derivative of complex transmission.
The leads and mesh remain fixed. Fabrication errors here are sampled
material offsets. The subsequent dispersive sweep evaluates low,
nominal and high permittivity and connects two identical networks.
The coarse grid demonstrates the workflow. Refine both the mesh and
the lead lengths before interpreting device performance.

``port_sweep`` tracks field overlap and sign independently at each end.
A channel cutoff requires separate bands. Degenerate modes need a
consistent external basis. For a calibrated pair of polarizations,
``polarization_block`` transforms the selected complex scattering
submatrix into the chosen orthonormal bases.

Given complex scattering samples at fixed reference planes, use
``fit_circuit`` with frequencies in Hz and a chosen number of simple
poles. For the negative imaginary time convention the loaded Q equals
the real pole frequency divided by twice the magnitude of its imaginary
part. Check the fit on withheld samples, verify passivity and vary the
order. A flat direct term limits its bandwidth. A stable fit alone does
not certify passivity or resolve an undersampled linewidth.

Open lossy apertures
--------------------

Install the ``open-ports`` extra. Set ``radiation=True`` to keep exterior
edges free, then call ``open_ports``. Each entry supplies boundary triangle
indices on a planar aperture, an effective index target and optionally
a mode count. The transverse solver preserves the aperture mesh, adds
exterior material and terminates the padded section with a rectangular
PML. The device uses a first-order radiation condition on the remaining
walls. The aperture operator projects onto the retained magnetic traces
using unconjugated products. Check the selected polarizations at both
ends. Independent eigenvectors have arbitrary phases.

.. literalinclude:: ../../examples/open_lossy_ports.py
   :language: python

Use straight uniform leads with passive isotropic permittivity. Increase
cladding extent, mode count and spatial resolution independently.
For this L-shaped aperture, the discrepancy from the single-mode uniform
power estimate fell from about 2.19 to 0.81 percentage points across
8, 12 and 16 transverse intervals. This is a consistency check. A small
algebraic residual alone cannot establish accurate transmission. For
nonorthogonal channels, integrate the combined fields for total power.

Time-domain optical envelopes
-----------------------------

The following single-resonance example uses a complex carrier envelope
with the negative imaginary time convention. The exact update for a
held input includes the prompt response at each sample. The abrupt switch
is an idealized test of the fitted pole. Physical predictions require a
fit covering the occupied sidebands and the relevant propagation delays.

.. literalinclude:: ../../examples/photonic_ring_down.py
   :language: python

The power after switch-off decays exponentially with time constant
``1 / (2 pi linewidth)`` for linewidth in Hz. To continue a run, start
the next time vector at the previous final instant and pass the returned
state as ``initial`` with the same model and carrier. Drop the repeated
boundary sample when joining consecutive output arrays.
