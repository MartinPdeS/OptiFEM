Measure optical modes
=====================

Run ``examples/optical_observables.py`` to reproduce a fiber measurement
and a tracked wavelength sweep. The vector solver retains the quadrature
samples used for integration. The observables below exclude cells whose
centroids fall inside an absorbing strip. Refine both the mesh and the
computational aperture before reporting weak tails or small splittings.

.. code-block:: python

   from OptiFEM.geometries import StepIndexFiber

   fiber = StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6,
                          core=1.450794341054928, cladding=1.444023621703261)
   modes = fiber.solve(wavelength=1550e-9, target_index=1.4475,
                       count=2, order=2, assembly_workers=4)
   print(modes.mode_field_diameters * 1e6)  # x and y in µm
   print(modes.confinement_factor(region="core"))
   print(modes.power_fractions)
   print(modes.gaussian_overlap(waist=4.6e-6))
   print(modes.nonlinear_coefficient(n2=2.6e-20) * 1e3)  # 1/(W km)

Beam size and coupling
----------------------

With :math:`I=|E_x|^2+|E_y|^2+|E_z|^2`, the reported x and y diameters
are four times the intensity-weighted standard deviations about each
mode's own centroid. The single diameter is their root mean square. For
a field proportional to :math:`\exp(-r^2/w^2)` this gives :math:`2w`.
The Gaussian estimate of numerical aperture is
:math:`2\lambda/(\pi\,\mathrm{MFD})`. It describes paraxial divergence.
The acceptance NA of a simple step-index fiber instead depends on the
core and cladding indices.

Gaussian overlap is the squared, normalized electric inner product with a
flat-phase transverse field on the same aperture. The waist is the
1/e amplitude radius in meters. The default center is the coordinate
origin. Set ``center=(x, y)`` for a displaced beam, and
``polarization=(1, 1j)`` for a particular Jones vector. Omitting polarization
maximizes the overlap separately for each mode, so avoid summing those
maxima as efficiencies for a single launch. This model excludes reflection,
beam curvature and impedance mismatch.

Confinement and nonlinear response
-----------------------------------

The confinement factor is the fraction of I in a named region.
Power fractions instead integrate the signed, time-averaged axial
Poynting flux. Local backward propagation can produce negative fractions.
Regions retain their geometry names across wavelength and bend sweeps.
For a low-level solver with an external material table, supply a Boolean
mask in cell order to ``power_fraction(region=mask)`` or
``confinement_factor(region=mask)``.

The scalar weak-guidance approximation for the Kerr coefficient is

.. math::

   \gamma = \frac{2\pi}{\lambda}
       \frac{\int n_2 I^2\,dA}{(\int I\,dA)^2}.

Pass a scalar or a value per triangle in m²/W. Specify ``region="core"``
to restrict the numerator to the core. For uniform nonlinearity throughout
the physical domain this reduces to :math:`2\pi n_2/(\lambda A_{eff})`.
It omits vectorial corrections that can matter at high index contrast.

Pairs and dispersion
--------------------

For a result with more than two modes, select a pair explicitly with
``modes.pair(first=0, second=1)``. The absolute real index difference
is birefringence only for polarization partners. The beat length is
:math:`\lambda/|\Delta\mathrm{Re}(n_{eff})|`. Equal phase indices
give infinite length. Very long beat lengths can reflect numerical
splitting of a degenerate pair. For even and odd supermodes of a matched
lossless directional coupler, the first complete transfer occurs at half
the beat length. Inspect fields to identify the pair before interpreting
``coupling_length``.

Use ``chromatic_dispersion`` and ``dispersion_slope`` with the same
wavelengths and tracked index arrays as :func:`OptiFEM.dispersion`.
The two new functions fit a local polynomial on up to five consecutive
samples of the real effective index. They return
:math:`D=-\lambda n''/c` in s/m² and
:math:`dD/d\lambda=-(n''+\lambda n''')/c` in s/m³. Multiply by
1e6 and 1e-3 respectively for ps/(nm km) and ps/(nm² km).
Third derivatives are sensitive to noise. Check grid spacing, branch
confidence and spatial convergence, particularly at endpoints.
