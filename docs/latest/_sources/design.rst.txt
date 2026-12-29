Optical design studies
======================

All lengths below are in meters. The vector solver uses
:math:`\exp(i\beta z-i\omega t)`. Use a positive target for forward modes.

Crystal axes and tensors
------------------------

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   crystal = fem.AnisotropicMaterial.uniaxial(
       ordinary_index=1.50, extraordinary_index=1.60, optical_axis=(1, 0, 1)
   )
   guide = fem.Waveguide(size=(1e-6, 2e-6), background=crystal, resolution=12)
   result = guide.solve(wavelength=1.55e-6, target_index=1.45, order=2)
   print(result.effective_indices, result.residuals)

Use ``AnisotropicMaterial(permittivity=...)`` for a complex 3 by 3 tensor
or a function of vacuum wavelength returning one. The rows and columns
follow x, y, z. Entries are relative permittivities. No symmetry, passivity
or crystal orientation is inferred. Scalar regions in the same section use
:math:`n^2 I`. GradedIndexFiber interpolates scalar indices only.

For a mesh, pass ``permittivity`` to :func:`OptiFEM.solve_vector_modes`.
Both a global tensor and an array of shape (triangles, 3, 3) are supported.
On a three-triangle mesh use the latter because (3, 3) retains its earlier
meaning of three diagonal triples. Diagonal triples use a squared-index
eigenproblem. Full matrices use a larger linear pencil with unknowns
:math:`(E_t,E_z,n_\mathrm{eff}E_t)` and signed index as eigenvalue.
This retains independent transverse and longitudinal coupling in each
direction. With bend and absorber scales :math:`J=\mathrm{diag}(s_x,s_y,h)`,
the permittivity becomes :math:`\det(J)J^{-1}\varepsilon J^{-T}`.
Mode reconstruction requires a nonzero index.

The tilted crystal regression in ``tests/test_design.py`` uses a separate
30-harmonic sine and cosine expansion for a conducting rectangle with
:math:`\varepsilon_{xz}=\varepsilon_{zx}=0.35`. Its reference index is
1.4528096044. The absolute differences on 4 by 8, 8 by 16 and 12 by 24
grids were 4.76e-6, 2.84e-7 and approximately 4e-8. The reference itself
has finite truncation error.

Symmetry and sweep recycling
----------------------------

.. code-block:: python

   box = fem.Waveguide(size=(2e-6, 1e-6), background=1, resolution=12)
   sweep = box.sweep(
       wavelengths=np.linspace(1.55e-6, 1.552e-6, 3), target_index=0.92,
       order=2, symmetry_x="magnetic", symmetry_y="electric", warm_start=True,
   )
   for modes in sweep:
       print(modes.effective_indices, modes.iterations, modes.recycled_vectors)

An electric mirror sets tangential E to zero. A magnetic mirror sets
tangential H to zero via the natural boundary condition. The rectangular
Waveguide API keeps the positive half of each requested axis. On an
already reduced mesh MaxwellSolver applies mirrors on minimum-coordinate
faces. A mirror replaces the absorber on that face. Fitted fibers support half and quarter
meshes as described in :doc:`sectors`. Curvature must be parallel to the mirror
plane. Confirm the geometry and tensor distribution are invariant under
the requested reflections, including the sign of mixed tensor components.

Only one symmetry class is computed. Fields and integrals refer to the
retained domain. For a symmetric quarter domain multiply power and
effective area by four to recover full-domain values at the same amplitude.
Use full-domain fields for diameters and arbitrary launch overlaps.

With ``warm_start=True``, wavelength and bend sweeps reuse the previous
block of coefficients, retaining random columns in the remaining search
space. Arnoldi uses a single combination of these vectors. Use one sweep
worker. Native assembly can still use several threads. A previous branch
may leave the search window. Check tracking confidence and compare with
independent solves near crossings. Fewer iterations need not reduce LU cost.

Design derivatives
------------------

.. code-block:: python

   spectral = box.sensitivity(
       wavelength=1.55e-6, target_index=0.92, order=2, steps={"wavelength": 1e-9}
   )
   print(spectral["wavelength"].effective_indices)  # per m

   def solve(*, width, index):
       """Return modes on fixed connectivity for a width in m and scalar index."""
       mesh = fem.rectangle_mesh(size=(width, 1e-6), shape=(12, 6))
       return fem.solve_vector_modes(
           space=mesh, refractive_index=index, wavelength=1.55e-6,
           target_index=0.92, order=2
       )

   derivatives = fem.sensitivity(
       solve=solve, parameters={"width": 2e-6, "index": 1.0},
       steps={"width": 2e-9, "index": 0.001},
   )
   print(derivatives["width"].effective_indices, derivatives["width"].index_change)

Each variable costs four additional solves. The routine compares both
central differences to assess step dependence. It matches each solution
to the nominal modes by electric field overlap. Inspect ``confidence``,
``connectivity_changed`` and ``index_change``. Remeshing noise can dominate
small differences. Repeat the study at finer resolution. A high subspace
confidence at a degeneracy cannot establish an individual mode derivative.

Derivatives of named observables
--------------------------------

Use ``observable_sensitivity`` with a deterministic callback returning
named scalar, complex or fixed-shape array measurements. This example
uses the optional Pint dependency. A conductor with area 1 cm² and
length 2 cm has conductance 0.02 S at the specified conductivity.

.. code-block:: python

   import OptiFEM as fem
   import pint

   u = pint.UnitRegistry()
   mesh = fem.box_mesh(size=[2, 1, 1] * u.cm, shape=(4, 2, 2))

   def measure(voltage, conductivity):
       conductor = fem.CurrentSolver(mesh=mesh, conductivity=conductivity)
       conductor.set_voltage(boundary="x_min", voltage=0)
       conductor.set_voltage(boundary="x_max", voltage=voltage)
       solution = conductor.solve()
       return {"power": solution.dissipated_power * u.W}

   study = fem.observable_sensitivity(
       evaluate=measure,
       parameters={"voltage": 2 * u.V, "conductivity": 4 * u.S / u.m},
       steps={"voltage": 10 * u.mV, "conductivity": 0.1 * u.S / u.m},
       bounds={"voltage": (2 * u.V, None)},
   )
   print(study.derivatives["voltage"]["power"].to("A"))
   print(study.change["voltage"]["power"], study.scheme, study.evaluations)

At 2 V the derivative of Joule power with respect to voltage is
0.08 W/V. A lower bound at the nominal voltage selects forward
differences. Conductivity uses centered differences. The calculation
requires eight evaluations, including the shared nominal solve.

Each derivative uses step h/2. The ``change`` entry reports its absolute
difference from the estimate at h. Repeat with different steps and
meshes to assess truncation and solver noise. A one-sided stencil needs
room for two full steps. Choose positive perturbations in compatible
units, using temperature differences for temperature steps.

A callback must return consistent observables, dimensions and shapes.
It owns mode tracking, interpolation onto common locations and any
phase alignment. Use ``sensitivity`` for the tracked optical quantities
described above. The general callback path uses finite differences.

Automatic absorbing layers
-----------------------------

.. code-block:: python

   slab = fem.Waveguide(size=(1.6e-6, 100e-9), background=3.48)
   for side in (-1, 1):
       slab.add_rectangle(name=str(side), width=200e-9, height=100e-9,
                          position=(side * 300e-9, 0), material=1.44)
   search = slab.optimize_pml(
       wavelength=1.55e-6, target_index=3.2, order=2,
       thicknesses=[(600e-9, 0), (800e-9, 0)], strengths=[3, 4],
       resolutions=[20, 32, 48], index_tolerance=1e-4, loss_tolerance=400,
   )
   print(search.thickness, search.strength, search.verification.report())
   if search.verification.converged:
       print(search.verification.modes.loss_db_per_m)

Automatic selection adds strips outside the supplied rectangular physical
box. Manual ``pml_thickness`` uses the interior of the supplied box. Include
enough physical buffer to contain the device. Geometry definitions must
extend correctly into the added area. A zero width leaves that axis closed.

The search tests each width and strength on three mesh levels by default,
then varies open-domain size, width and strength separately. The score is
the worst index or attenuation change divided by its tolerance. Candidates
with failed tracking or failed verification cannot pass. For the strongly
leaking slab above, a selected loss of 78829.47 dB/m compares with the
outgoing reference of 78833.64 dB/m. Choose tolerances for the application.
Numerical stability does not establish accuracy for very weak losses.
Use ``guide.solve(pml="auto", ...)`` with the same options to require a
passing result and raise an exception if the search is inconclusive.
