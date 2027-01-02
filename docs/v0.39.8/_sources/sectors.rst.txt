Rotational and mirror symmetry
==============================

A cyclic problem needs one wedge and one angular phase class. For six
sectors the wedge spans 60 degrees counterclockwise from the positive
x axis. Solve one class at a time.

.. code-block:: python

   import OptiFEM as fem

   fiber = fem.geometries.StepIndexFiber(
       core_radius=4.1e-6, outer_radius=32.8e-6, core=1.4507,
       cladding=1.444, resolution=5,
   )
   modes = fiber.solve(
       wavelength=1550e-9, target_index=1.4475, order=2,
       rotation=fem.Rotation(sectors=6, harmonic=1),
   )
   print(modes.effective_indices, 6 * modes.effective_area)  # index and m²

The upper ray traces equal the lower ray traces rotated by the sector
angle and multiplied by exp(2π i m/N). Here m is the harmonic and N the
number of sectors. Harmonics separated by N belong to the same class.
For m = 0 the traces are periodic. In a reciprocal isotropic round fiber
the two HE11 helicities correspond to m = ±1. The angular class alone
does not identify the radial family.

The solver matches radial edges by radius, accounting for edge orientation
and the two endpoint basis functions at second order. The longitudinal
scalar at the center vanishes for nontrivial phases. It applies the
conjugate constraint projection to both sparse matrices before solving.
A tensor material must repeat after rotation of both the position and
the tensor axes. The caller must establish that symmetry.

* :doc:`Solve a sixth of a fiber <gallery/2D/cyclic_fiber>` and compare
  :doc:`angular classes <gallery/2D/angular_classes>`.
* :doc:`Select a linear polarization <gallery/2D/fiber_parity>` with
  mirrors. Step-index and graded-index fibers support half and quarter
  meshes. A mirror fixes parity and can exclude a desired branch.
* Use :func:`OptiFEM.sector_mesh` for a custom cell-index distribution.
  The two radial sides must have matching straight edges. The outer
  arc is conducting. Rectangular PML, bends and simultaneous mirrors
  are unsupported in the cyclic solve.

Power and effective area scale with the number of repeated sectors.
The effective index and normalized region fractions are unchanged.
Full-domain diameters and arbitrary input overlaps require full fields.
