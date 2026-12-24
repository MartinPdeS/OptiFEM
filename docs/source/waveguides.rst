Build and compare waveguides
============================

Start with a rectangular silicon strip in dispersive silica. Coordinates
are relative to the center of the outer box. All lengths are in meters.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   guide = fem.Waveguide(size=(3e-6, 2e-6), background="silica", resolution=32)
   guide.add_rectangle(name="strip", width=500e-9, height=220e-9, material=3.48)
   modes = guide.solve(wavelength=1550e-9, target_index=2.45, order=2)
   print(modes.effective_indices, modes.effective_area * 1e12)  # index, µm²

The outer wall is perfectly conducting. Increase the box size separately
from the resolution to measure its influence. For open problems see
:doc:`vector`. This example holds silicon's index fixed, so the resulting
dispersion omits its material contribution.

Geometry and materials
----------------------

Add circles, axis-aligned ellipses, rectangles and convex polygons with
unique names. Later regions take precedence. For a ring, add the outer
disk and then a smaller disk of the background material. Use
``guide.mesh()`` to inspect the space, integer triangle labels and ordered
names. The mesh inserts shape coordinates as grid lines, then splits cut
triangles at interpolated crossings. Straight segments approximate curved
interfaces. Check area convergence for small features and inspect mesh
quality near close boundaries. Unresolved regions raise an error.

``fem.material_library`` contains vacuum and two lossless Sellmeier fits.
The library uses the recorded validity intervals from the
`Malitson silica data <https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/SiO2/nk/Malitson.yml>`_
and `SCHOTT N-BK7 data <https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/specs/schott/optical/N-BK7.yml>`_.
Supply the library key, a scalar complex index, a callable accepting meters,
or a PyOptik material with ``compute_refractive_index``. PyOptik is optional.
Use unsquared resonance wavelengths in meters with ``Material.sellmeier``.

.. code-block:: python

   film = fem.Material.tabulated(
       wavelengths=[1500e-9, 1600e-9], indices=[1.60 + 0.001j, 1.59 + 0.002j]
   )
   print(film(wavelength=1550e-9))

The table interpolates real and imaginary parts linearly. Positive imaginary
index denotes attenuation. Extrapolation raises an error.

Sweeps and convergence
----------------------

.. code-block:: python

   grid = np.linspace(1530e-9, 1570e-9, 5)
   tracked = guide.sweep(wavelengths=grid, target_index=2.45, order=2, workers=2)
   indices = np.stack([result.effective_indices for result in tracked])
   print(fem.group_index(wavelengths=grid, effective_indices=indices)[2])

   study = guide.convergence_study(
       wavelength=1550e-9, target_index=2.45, resolutions=[16, 24, 32],
       orders=[1, 2], workers=2,
   )
   print(study.summary())

   cases = [dict(wavelength=1550e-9, target_index=shift) for shift in (2.45, 1.8)]
   independent = fem.parameter_sweep(solve=guide.solve, cases=cases, workers=2)

A wavelength sweep shares native geometry and tracks electric overlap.
For independent cases, pass any thread-safe keyword solver, including a
function that builds a new guide at each width. Results retain input order.
Each concurrent solve owns separate matrices and factors. Reduce workers
when memory is limited.

The study records wall time including meshing, triangle counts, effective
area, loss, eigenpair residuals and index changes. The first change at each
order is undefined. Columns follow distance to the squared shift. Check
field identity near crossings. A small algebraic residual does not bound
mesh error. Run ``examples/waveguide.py`` for a complete calculation.

Interactive fields
------------------

With the ``preview`` extra installed, select a field and mode in the dropdown.
The mesh shows triangle centroid values including any absorbing strips.

.. code-block:: python

   modes.plot(component="Ey", part="real", show_edges=True).show()
   study.plot().show()

Intensity is the sum of squared electric magnitudes. Poynting displays
time-averaged axial power flux. Polarization shows twice the imaginary part
of conjugate Ex times Ey divided by transverse intensity, zero at nodes.
Choose magnitude, phase in radians, real or imaginary parts of phasors.
The logarithmic view discards sign.

Reuse a solver
--------------

.. code-block:: python

   section = guide.mesh()
   solver = fem.MaxwellSolver(space=section.space, order=2)
   for wavelength in grid:
       index = section.refractive_index(wavelength=wavelength)
       result = solver.solve(wavelength=wavelength, refractive_index=index, target_index=2.45)
       print(wavelength, result.effective_indices)

The native plan owns connectivity, gradients and quadrature. Each solve
assembles the two sparse operators and factors the shifted system. The
default block iteration supports degenerate groups. With the optional
``scipy`` extra, select ``eigensolver="arnoldi"`` for restarted ARPACK
iteration. Both paths check the original generalized residual. Increase
``subspace_size`` for clustered modes. Arnoldi needs at least two spare
vectors beyond the requested count and can miss repeated eigenvalues.

Fit a curved material interface
-------------------------------

Use ``guide.mesh(resolution=32, fit_interfaces=True)`` for a section
with curved boundaries. Each cut edge is intersected once by bisection
and the neighboring triangles share the same vertex. This improves the
location of each vertex while keeping the connecting segment straight.
Features enclosed entirely within an element still require finer spacing.

For an ellipse with radii 1.1 and 0.7 µm centered at (0.2, −0.3) µm
in a 5 by 3 µm domain, the area reference is 0.77π µm². The relative
area errors at fixed element counts were as follows.

========== ========= ============= =========
Resolution Triangles Interpolation Bisection
========== ========= ============= =========
16               628        1.158%    0.577%
32             1,956        0.332%    0.192%
64             5,668        0.139%    0.063%
========== ========= ============= =========

The area error decreases by factors of about three under refinement.
This test measures geometry accuracy only. Check field convergence
separately for your operating wavelength.
