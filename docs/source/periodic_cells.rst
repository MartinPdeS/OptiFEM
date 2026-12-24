Periodic cells and validation
=============================

The field of an infinite periodic crystal picks up a phase when translated
by a lattice period. Use a real, positive dielectric grid in xyz order and
supply wavevectors in reciprocal-lattice coordinates. A displacement of one
cell along x multiplies both phasors by exp(2πi kx).

.. code-block:: python

   import numpy as np
   from OptiFEM import solve_bloch_3d

   period = 1e-6  # m
   dielectric = np.array([1.0, 4.0])[:, None, None]
   path = [[kx, 0, 0] for kx in np.linspace(0, 0.5, 9)]
   bands = solve_bloch_3d(periods=[period] * 3, permittivity=dielectric,
                          wavevectors=path, bands=4, cutoff=2)
   electric, magnetic = bands.fields(index=8, band=0)  # V/m and A/m
   print(bands.frequency[:, 0] * period / 299792458)
   print(bands.residual.max())

The transverse magnetic plane-wave expansion solves the vector curl-curl
problem with two polarizations per reciprocal offset. Fourier coefficients
of inverse permittivity include the exact integral over each voxel.
Increase the cutoff independently of voxel resolution. The method assumes
rectangular cells, unit relative permeability, fixed lossless scalar
permittivity and exp(−iωt). The separate ``MaxwellVolume`` interface
uses edge elements and wavevectors in rad/m.

Magnetic modes have unit RMS amplitude. The electric field follows from
Ampère's law. Pass ``positions`` in metres for direct evaluation at any
points, or omit it for an inverse FFT on the voxel centers. Two zero
limits appear at Γ. Choose a positive frequency for field inspection.
Frequency sorting can exchange modes at crossings, and sampling a line
cannot certify a complete three-dimensional gap.

Analytical checks
-----------------

For two equal layers of index 1 and 2, the transfer matrix at the lower
X edge gives cos(π fa/c) = 2/3. Its normalized frequency is about 0.26772.
Cutoffs 1, 2 and 3 give 0.28850, 0.27446 and 0.27285. The decreasing error
illustrates slow convergence at sharp dielectric interfaces. A small
matrix residual alone does not bound this error.

For guided transmission, the one-wavelength empty guide has complex
transmission 1. The report compares the entire phasor, including its
phase. The three levels double all interval counts.

Build a validation report
-------------------------

From the engine checkout, run

.. code-block:: console

   python validation/scalability.py > scalability.json
   python validation/report.py --benchmarks scalability.json

Open ``build/validation/index.html``. The accompanying ``report.json``
contains references, thresholds, times and selected peak RSS measurements.
The CI references job uploads the folder. Pass ``--baseline previous/report.json``
to see error changes at matched levels. Pass ``--ecosystem`` to run the
optional MomentRT, PyFiberModes, PyMieSim, PyOptik and SuPyMode comparisons
when installed. A skipped suite is labeled separately.

Auxiliary-space Maxwell solves
------------------------------

Install the optional ``OptiFEM[scipy]`` extra and set
``solver="auxiliary"`` on ``solve_maxwell_3d``, ``sweep_maxwell_3d`` or
``solve_scattering_3d`` for first-order tetrahedra. The right preconditioner
combines diagonal smoothing with incomplete factorizations of a scalar
gradient system and three Cartesian nodal projections. The small imaginary
shift applies only to those approximations. The stopping criterion uses
the original free-edge residual. This method assembles a sparse matrix.
Use ``matrix_free`` for element-by-element products. Benchmark both on
your mesh before choosing a solver. Resonances and material contrast can
change convergence substantially.
