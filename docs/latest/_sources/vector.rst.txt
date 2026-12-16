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
:doc:`HE11 polarization pair <gallery/2D/vector_fiber>`. Use linear
triangles with a ring on the material boundary. Ask for two modes and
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
* Each mode has peak sampled electric magnitude 1 V/m. The sign of
  ``mode.power`` follows the axial Poynting flux. The integral uses
  centroid quadrature. For a forward lossless mode with positive power,
  divide both fields by the square root of that power to obtain a 1 W
  normalization under the same quadrature.
* For anisotropy, pass ``permittivity=(eps_x, eps_y, eps_z)`` in place
  of ``refractive_index``. Values are relative permittivities in the mesh
  axes. A table of shape (triangles, 3) assigns a different diagonal to
  each element.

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
   print(min(overlaps), velocity[5, 0], beta2[5, 0])  # dimensionless, m/s, s²/m

Pairing uses the largest remaining electric overlap, then aligns phase.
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
between the waveguide and absorber. Resolve the strip with several cells.

Vary the buffer, strip thickness, strength and mesh independently.
A mode concentrated in the strip or moving strongly under these changes
may be a box or absorber mode. Fields in stretched coordinates are
computational. The returned power includes those cells. A small algebraic
residual alone cannot establish radiation loss.

Discretization
--------------

The transverse unknown uses lowest-order Nédélec edge elements with
one orientation per shared edge. The longitudinal unknown is
:math:`E_z/(i n_\mathrm{eff})` on linear nodes. This scaling assumes
nonzero propagation constant. A complex shift-invert subspace iteration
solves for squared effective index. For related weak-form derivations see
the `DOLFINx waveguide example <https://docs.fenicsproject.org/dolfinx/v0.7.2/python/demos/demo_half_loaded_waveguide.html>`_.
