Eigenmode expansion
===================

Use eigenmode expansion (EME) to propagate a finite set of guided modes
through uniform sections separated by abrupt interfaces. Start with a
conducting rectangular guide containing a short higher-index layer.

.. code-block:: python

   import OptiFEM as fem

   mesh = fem.rectangle_mesh(size=(2e-6, 1.2e-6), shape=(12, 8))
   solver = fem.MaxwellSolver(space=mesh, order=2)
   port = solver.solve(wavelength=1.55e-6, target_index=1.4, refractive_index=1.45)
   layer = solver.solve(wavelength=1.55e-6, target_index=1.96, refractive_index=2)
   result = fem.eigenmode_expansion(
       sections=[port, layer, port], lengths=[0, 3e-6, 0],
   )
   print(result.transmission, result.reflection, result.mismatch)

The length of every section is in meters. Zero port lengths place the
reference planes directly at the two interfaces. The scattering matrix
orders left modes before right modes. Its columns correspond to incoming
unit-power excitations and rows to outgoing amplitudes. For example,
``result.transmission[:, 0].sum()`` gives the total transmitted fraction
for excitation of the first left mode. Use the complex scattering matrix
for coherent superpositions.

Method and checks
-----------------

The solver uses the tangential fields at FEM quadrature points, normalizes
each incident mode to one watt and projects electric continuity onto the
left magnetic basis and magnetic continuity onto the right electric basis.
Backward waves reverse transverse H. Uniform propagation contributes
exp(i β L). A Redheffer star product combines the sections including
repeated reflections.

* :doc:`Inspect a two-mode step <gallery/2D/eme_interface>`. For the
  first TE mode in the example, the reflected fraction at one interface
  is about 0.02827.
* :doc:`Sweep a cavity <gallery/2D/eme_cavity>` without recomputing
  transverse eigenmodes.
* :doc:`Build a quarter-wave stack <gallery/2D/eme_mirror>` and check
  reflection as the number of periods grows.

Use identical transverse meshes, quadrature, wavelength and symmetry
conditions. Supply straight, reciprocal, lossless sections with a
z-reflection-symmetric material and power-orthogonal propagating modes.

Inspect both ``power_error`` and ``mismatch``. The latter reports the
largest relative tangential field jump over unit excitations at each
interface, normalized by the sum of the two field norms. Power balance
can hold even with severe basis truncation. Increase the mode count and
refine the mesh independently before trusting a prediction.

Reuse interfaces and resolve a taper
---------------------------------------

Build a plan once for a length sweep. Changing the wavelength, mesh or
material requires new modes and a new plan.

.. code-block:: python

   plan = fem.EMEPlan(sections=[port, layer, port])
   for length in (0, 1e-6, 2e-6):
       response = plan.solve(lengths=[0, length, 0])
       print(length, response.transmission[0, 0])

Set ``evanescent=True`` to retain internal modes with positive imaginary
propagation constant and zero real part. They are scaled by the magnitude
of reactive flux. Internal amplitudes then have no traveling-power
interpretation. Avoid modes at cutoff, where this normalization vanishes.
The example in ``examples/adaptive_eme.py`` sweeps a below-cutoff barrier.

For a continuously varying guide, pass a function of distance in metres
to ``adaptive_expansion``. It evaluates the two end bases once, then
streams midpoint sections at successively doubled resolutions. Check
``history["converged"]`` and the maximum absolute complex amplitude
changes in ``history["changes"]``. Two successive changes must meet
the tolerance. Put known abrupt interfaces at explicit section boundaries
because midpoint sampling can miss narrow features.
