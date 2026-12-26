Vector waveguide modes
======================

Use :doc:`modes` for a weakly guiding scalar fiber calculation. Use this
experimental solver when the direction of the electric field matters.
Start with a metal waveguide so that the wall condition is exact.

Check one mode
--------------

The empty guide is 2 µm wide and 1 µm high. A perfectly conducting wall
forces the tangential electric field to vanish. For the fundamental
TE10 mode, the transverse field has a single maximum across the width.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   width, height = 2e-6, 1e-6  # m
   wavelength = 1.55e-6  # m
   space = fem.rectangle_mesh(size=(width, height), shape=(32, 16))
   mode = fem.solve_vector_modes(
       space=space, wavelength=wavelength, refractive_index=1,
       target_index=0.92,
   )
   reference = np.sqrt(1 - (wavelength / (2 * width))**2)
   print(mode.effective_indices[0], reference, mode.residuals[0])

Compare the :doc:`field map <gallery/2D/vector_waveguide>` and the
:doc:`convergence table <verification>`. The shift selects modes near
a chosen squared index. Placing it exactly on a discrete eigenvalue
can make the factorization singular.

A fiber with two polarizations
------------------------------

For a circular dielectric core, follow the
:doc:`HE11 polarization pair <gallery/2D/vector_fiber>`. Use a ring of nodes on the material boundary. For curved elements see
:doc:`optical_design`. Ask for two modes and
place the shift between the cladding and core indices. The gallery
evaluates the longitudinal field fraction directly on the triangles.
Each member of a degenerate pair can have a different orientation when
the mesh changes. Compare the pair of effective indices and repeat the
calculation with a larger cladding.

Interpret the arrays
--------------------

The convention is :math:`\exp(i\beta z-i\omega t)`, with
:math:`\beta=k_0 n_\mathrm{eff}`. Positive imaginary index attenuates
amplitude along positive z. Power decays at twice the amplitude rate.

* ``mode.electric[t, :, m]`` gives the three electric components in V/m
  at the centroid of triangle t for mode m. Magnetic components use A/m.
* The solver sets the peak centroid electric magnitude to 1 V/m.
  ``mode.power`` integrates axial flux over the entire mesh. The solver
  now retains quadrature samples for integration, so power can differ
  from earlier centroid estimates. Treat the field arrays as read-only.
* For anisotropy, pass ``permittivity=(eps_x, eps_y, eps_z)`` in place
  of ``refractive_index``. Values are relative permittivities in the mesh
  axes. A table of shape (triangles, 3) assigns a different diagonal to
  each element.

Normalize and project modes
---------------------------

.. code-block:: python

   unit = mode.normalized(power=1.0)  # W per forward mode
   print(unit.physical_power, unit.effective_area, unit.loss_db_per_m)
   amplitudes = unit.coupling(other=mode)
   print(abs(amplitudes) ** 2)

Power normalization, effective area and coupling exclude cells with
centroids in the absorber. Align strip edges to the mesh. Effective area
in m² is the squared integral of electric intensity divided by the integral
of intensity squared. This unweighted estimate uses all components and
requires mesh refinement to resolve the fourth moment.

Coupling uses the symmetric electric and magnetic flux overlap on a common
mesh at one wavelength and element order. Squared magnitudes describe
matched lossless mode projections. They do not include interface reflection
or describe distributed coupling per meter. Use adjoint analysis for
nonorthogonal lossy modes. Attenuation in dB/m includes material absorption.
Only attribute it to leakage after ruling out material and numerical loss.

Track a wavelength sweep
------------------------

.. code-block:: python

   wavelengths = np.linspace(1.50e-6, 1.60e-6, 11)
   sweep = fem.sweep_vector_modes(
       space=space, wavelengths=wavelengths, refractive_index=1,
       target_index=0.92, workers=2,
   )
   indices = np.stack([result.effective_indices for result in sweep])
   overlaps = [abs(a.overlap(other=b)[0, 0]) for a, b in zip(sweep, sweep[1:])]
   velocity, beta2 = fem.dispersion(wavelengths=wavelengths, effective_indices=indices)
   groups = fem.group_index(wavelengths=wavelengths, effective_indices=indices)
   print(groups[5, 0])
   print(min(overlaps), velocity[5, 0], beta2[5, 0])  # dimensionless, m/s, s²/m

Pairing maximizes the sum of absolute overlaps, then aligns phase.
A sudden drop can mean that the desired mode left the search window.
Increase ``count`` and reduce the wavelength step. At a degeneracy,
individual eigenvectors can rotate within the same physical subspace.
Check the entire group before interpreting dispersion. Repeat with finer
spatial and wavelength grids, especially for second derivatives.

Open boundaries and loss
------------------------

On a rectangular mesh, ``pml_thickness`` sets the width in meters of a
perfectly matched layer **inside** each wall. A quadratic coordinate
stretch reaches ``pml_strength`` at the exterior. Leave a physical buffer
between the waveguide and absorber. Use a pair such as
``pml_thickness=(600e-9, 0)`` for x strips only. Resolve the strip with several cells.

Vary the buffer, strip thickness, strength and mesh independently.
A mode concentrated in the strip or moving strongly under these changes
may be a box or absorber mode. Fields in stretched coordinates are
computational. The returned power includes those cells. A small algebraic
residual alone cannot establish radiation loss.

Discretization
--------------

The default uses one transverse unknown per edge. Pass ``order=2`` to
``solve_vector_modes`` on a linear or quadratic triangle mesh for two
oriented traces per edge, two interior functions and quadratic longitudinal
nodes. For curved geometry, the C++ plan applies the covariant Piola
transform and the inverse determinant curl scaling at each of twelve
quadrature points. Integration weights include the local area change.
On straight triangles the six-point rule integrates degree-four products exactly for
cellwise constant tensors. The longitudinal unknown is
:math:`E_z/(i n_\mathrm{eff})` on matching nodal elements. This scaling assumes
nonzero propagation constant. A complex shift-invert subspace iteration
solves for squared effective index. For related weak-form derivations see
the `DOLFINx waveguide example <https://docs.fenicsproject.org/dolfinx/v0.7.2/python/demos/demo_half_loaded_waveguide.html>`_.

Resolve a small modal splitting
-------------------------------

For a smooth mode, ``order=3`` gives three oriented transverse traces per
edge, six interior transverse functions and a ten-function cubic longitudinal
space. The 12-point rule integrates degree-six products on straight cells.
Curved geometry remains quadratic. Refine both the geometry and the field
when comparing a small difference of large indices.

.. code-block:: python

   import OptiFEM as fem

   guide = fem.Waveguide(size=(6e-6, 5e-6), background=1.44)
   guide.add_ellipse(name="core", radii=(1.1e-6, 0.85e-6), material=1.50)
   study = guide.verify(
       wavelength=1.55e-6, target_index=1.47, count=2,
       curved=True, order=3, resolutions=[8, 12, 16, 20],
       index_tolerance=1e-5, splitting_tolerance=1e-7,
       check_order=True, stop_when_stable=True,
   )
   print(study.report())
   print(study.modes.birefringence)

The splitting tolerance is an absolute change in the dimensionless gap
between the real parts of two indices. Confirm that these are orthogonal
polarizations of the same spatial mode. The same calculation also applies
to even and odd supermodes, where the physical interpretation differs.
The mesh check needs two successive changes below tolerance. Inspect the
domain and order checks separately. A failed check calls for more work
before quoting digits.

Use ``curved=True`` on separated circular or elliptical inclusions without
mirror cuts or Boolean operations. Interface nodes are projected onto the
ellipse. The field order is independent of this map. Use the existing
radial geometry option for a concentric fiber.

For a leaky guide use ``guide.optimize_pml`` with a loss tolerance in dB/m.
Add ``relative_loss_tolerance=0.01`` to require stability to one percent
per tracked branch. A pair of zero losses cannot establish relative accuracy.
When selecting two modes, pass ``splitting_tolerance`` as well. The candidate
ranking includes both changes. Inspect the width, strength and domain
perturbations before interpreting weak attenuation. The ``pml="auto"``
solve raises if the selected candidate fails verification.

Follow an avoided crossing
--------------------------

.. code-block:: python

   from functools import partial
   import numpy as np

   solve = partial(guide.solve, target_index=1.47, resolution=16,
                   count=2, curved=True, order=2)
   modes = fem.adaptive_mode_sweep(
       solve=solve, wavelengths=np.linspace(1.50e-6, 1.60e-6, 7),
       minimum_overlap=0.95, max_depth=8,
   )
   wavelengths = np.array([mode.wavelength for mode in modes])
   indices = np.stack([mode.effective_indices for mode in modes])
   velocity, beta2 = fem.dispersion(wavelengths=wavelengths, effective_indices=indices)
   print(velocity[:, 0], beta2[:, 0])  # m/s and s²/m

Weak overlap or a reversal in the real index ordering triggers bisection.
At degeneracy, only the joint subspace can be identified. Recheck with
a smaller initial step to detect narrow crossings that went unsampled.
Local fits use up to five frequencies. Compare derivatives over multiple
wavelength spacings and mesh levels, especially near one-sided endpoints.
