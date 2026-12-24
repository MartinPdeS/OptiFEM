Fitted fibers, bends and numerical checks
=========================================

Choose a cross section
----------------------

Use the constructors in ``OptiFEM.geometries`` with the same material
specifications as :doc:`waveguides`. All lengths are in meters.

.. code-block:: python

   import numpy as np
   from OptiFEM.geometries import StepIndexFiber, StripWaveguide

   wavelength = 1550e-9
   fiber = StepIndexFiber(core_radius=4.1e-6, outer_radius=32.8e-6,
                          core=np.hypot(1.444023621703261, 0.14), cladding="silica")
   result = fiber.verify(wavelength=wavelength, target_index=1.4475,
                         count=2, order=2, resolutions=[3, 4, 5], index_tolerance=1e-6)
   print(result.report())
   print(result.modes.effective_indices)

The step-index and graded-index constructors use a circular conducting
outer wall. Resolution counts radial intervals in the core. The default
``geometry_order=2`` projects edge midpoints onto the core and exterior
circles. The graded model samples a power law in squared index once per
core shell. Use a larger outer radius to test the conducting boundary.
Use a rectangular domain with a circular inclusion for a PML.

The other templates use a rectangular box and straight interface segments.
Each ellipse seeds at least six subdivisions across its diameter when
unclipped. Inspect the mesh and area of small features, especially at narrow
gaps. Multiple guide dimensions can yield the same subdivision count.

* Ring, multicore, photonic crystal, hollow-core and antiresonant fibers
  describe distinct optical cross sections. The photonic crystal lattice
  has a missing central site. The antiresonant model uses a single ring
  of capillaries. Check the physical jacket and exterior for your design.
* PANDA and bow-tie templates model optical regions only. They do not
  solve for stress or photoelasticity. A D-shaped fiber has a polished
  plane perpendicular to x.
* Strip, rib, slot, suspended, coupled and hybrid plasmonic guides use
  rectangular materials. The multilayer stack is ordered bottom to top.
  The subwavelength array is periodic over a finite transverse span.
  All sections remain invariant in the propagation coordinate.

Bend a guide
------------

.. code-block:: python

   guide = StripWaveguide(width=500e-9, height=220e-9, core=3.48,
                          size=(4e-6, 3.6e-6), resolution=36)
   radii = np.array([20, 10, 5]) * 1e-6
   settings = dict(wavelength=wavelength, target_index=2.45,
                   order=2, pml_thickness=600e-9)
   sweep = guide.sweep_bending_radius(radii=radii, bend_angle=0,
                                      workers=2, minimum_overlap=0.9, **settings)
   for radius, modes in zip(radii, sweep):
       print(radius, modes.effective_indices, modes.tracking_confidence)

The bend radius R refers to the bounding-box center. The angle in radians
points outwards from +x towards +y. The propagation distance is arc length
at R. A straight guide is obtained by omitting the radius. The axis must
remain outside the box. A constant-curvature solve describes a uniform arc.
It does not include entrance or exit transitions.

For transverse coordinates relative to the center, the axial scale is
:math:`h=1+(x\cos\theta+y\sin\theta)/R`. The two transverse PML stretches
are :math:`s_x,s_y`. The solver multiplies both diagonal constitutive
tensors by :math:`(s_y h/s_x, s_x h/s_y, s_x s_y/h)` at quadrature points.
Inside absorbing strips the radial position uses the integrated complex
stretch. Physical axial phasors outside the strips divide their covariant
components by h. Total loss includes material absorption and numerical
boundary effects. A conducting wall alone cannot establish radiation loss.

Track and verify
----------------

Wavelength and bend sweeps maximize total absolute electric overlap across
the assignment and align phases. For independent parameter cases pass
``track=True`` to ``parameter_sweep`` or call ``track_modes(results=...)``.
Across meshes the comparison uses both sets of centroids with nearest
samples in the other mesh and skips absorbing cells. Coordinates must use
the same physical frame. This approximate score can miss unresolved
localized fields. SciPy accelerates the search if installed.

At a degeneracy, the smallest singular value of the overlap of orthonormal
group bases measures subspace retention. A high score can accompany a
rotation of the individual polarizations. The solver preserves the computed
eigenpairs. Reduce the step or request more modes if confidence drops.

.. code-block:: python

   study = guide.verify(bend_radius=radii[-1], resolutions=[24, 36, 48],
                        index_tolerance=0.005, loss_tolerance=1.0, **settings)
   print(study.report())

The final two resolution changes must pass. Repeated identical meshes
fail the refinement check. The default domain check increases box dimensions
by 25 percent at similar nominal spacing. Circular meshes retain their
core resolution. Set ``domain_factor=None`` for a fixed physical metal
wall. With a PML the solver separately increases strip width and strength
by 50 percent, preserving the physical buffer in the width test. Set
``check_order=True`` to compare field orders on the finest geometry.

An index tolerance is absolute and applies to the complex index. Supply
an absolute loss tolerance in dB/m to require a separate loss check.
Inspect the individual changes. A tolerance larger than the loss cannot
establish its sign or relative accuracy. These tests quantify sensitivity
to the chosen perturbations. They do not certify the physical error.

See ``examples/curved_fiber.py`` and ``examples/verified_bend.py`` for runnable
examples and :doc:`verification` for independent comparisons.
