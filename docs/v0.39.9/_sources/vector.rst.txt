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

Resolve a coherent field
------------------------

Use ``basis.decompose(other=incident)`` when the forward basis vectors
are independent but overlap. Both arguments are ``VectorModes`` on the
same mesh, physical region, quadrature and wavelength. Each column
of the result corresponds to one incident field.

With the optional ``OptiFEM[units]`` extra, Pint quantities can specify
mesh lengths, wavelength, PML thickness, bend radius, bend angle, beam
dimensions, nonlinear index and normalization power. Numeric inputs
retain their documented SI conventions. Solver results remain numeric.

.. code-block:: python

   import numpy as np
   import pint
   import OptiFEM as fem

   u = pint.UnitRegistry()
   mesh = fem.rectangle_mesh(size=(2 * u.um, 2 * u.um), shape=(5, 5))
   basis = fem.solve_vector_modes(
       space=mesh, wavelength=1550 * u.nm, target_index=1.45,
       permittivity=np.array([1.5, 1.51, 1.5]) ** 2, order=2, count=2,
   )
   incident = basis.normalized(power=3 * u.mW)
   result = basis.decompose(other=incident)
   print(result.amplitudes)  # sqrt(W)
   print(result.projected_power)  # 0.003 W per incident field
   print(result.condition)

The projection solves the power Gram system :math:`G a = b` after
normalizing each basis mode to one watt. The projected power
:math:`a^\dagger G a` includes interference. For two unit-power modes
with real overlap :math:`1/\sqrt{2}`, amplitudes +1 and −1 give
:math:`2-\sqrt{2}` watts. The calculation rejects nonpositive and
nearly singular bases. The default minimum eigenvalue ratio is
``1e-10``. Use a common forward, positive-power subspace. Lossy
biorthogonal projections and interface reflections require separate
analysis.

For a nodal Pint array, ``mesh.integrate_quantity(values=field)``
includes the domain measure. Set ``boundary=True`` for the exterior.
On a planar mesh, integrating W/m² over the domain yields watts.
Use ``.to("W")`` on the result to check that dimension. The integration
uses the nodal basis, while modal power uses electromagnetic quadrature.

Project modes in a lossy guide
------------------------------

Loss can destroy orthogonality under the conjugated power product.
For reciprocal projections, use backward fields from the transposed material
problem. Supply the original material tensor and positive forward
target to both solves. The example reverses two incident columns so
the expected coefficient matrix has ones off the diagonal.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   mesh = fem.rectangle_mesh(size=(1e-6, 2e-6), shape=(5, 10))
   epsilon = np.array([[2.25, 0.04j, 0.35], [-0.04j, 2.25, 0], [0.35, 0, 2.4]])
   settings = dict(
       space=mesh, wavelength=1.55e-6, permittivity=epsilon + 0.01j * np.eye(3),
       target_index=1.36, order=2, count=2,
   )
   forward = fem.solve_vector_modes(**settings)
   backward = fem.solve_backward_modes(**settings)
   source = forward.pair(first=1, second=0)
   projection = forward.decompose_lossy(other=source, backward=backward)
   print(projection.coefficients)
   print(projection.electric_error, projection.magnetic_error)
   print(projection.condition, projection.minimum_pairing)

The tests use the unconjugated Lorentz pairing

.. math::

   B(l,r) = \int_A (\mathbf E_l \times \mathbf H_r
          - \mathbf E_r \times \mathbf H_l)\cdot\hat z\,dA.

The backward solver reflects the transposed permittivity with
:math:`R=\mathrm{diag}(1,1,-1)` and returns signed indices. Electric
components transform by :math:`R` and magnetic components by :math:`-R`.
The physical integral excludes absorbing strips. Refine both the mesh
and absorbing layer when the field reaches the outer boundary.

Rows correspond to the original forward basis, columns to the incident
fields. Coefficients retain the original scale and phase. Their squared
magnitudes need not sum to the incident power. Inspect the relative
electric and magnetic reconstruction errors and the condition number
of the scaled pairing matrix. Small singular values can indicate a
mismatched or nearly dependent basis. The cutoff alone cannot diagnose
an exceptional point.

Use ``mirror_z=True`` instead of supplying backward modes only for a
reciprocal material invariant under axial reflection. For a common positive-power
forward subspace see ``decompose`` above.

Bent guides and cyclic sectors
------------------------------

For a constant bend, axial reversal preserves the transverse curvature
direction and the diagonal metric. In a straight cyclic sector the
backward test uses the opposite angular harmonic. Its phase cancels the
forward seam phase in the Lorentz integral. A fixed bend direction breaks
rotational symmetry, so use a full cross section for bends. The existing
cyclic formulation also excludes rectangular PML strips.

Use ``solve_adjoint_modes`` for the conjugated dual. It time-reverses the
backward fields, conjugating the electric field and reversing the sign
of the conjugated magnetic field. Its effective indices are conjugates
of the corresponding forward indices. Keep the unconjugated backward
fields for ``decompose_lossy``. Near degeneracy check the paired subspace
before assigning individual modes.

.. literalinclude:: ../../examples/reciprocal_modes.py
   :language: python

Qualify small confinement losses
--------------------------------

Install the ``precision`` extra. This example compares two independent
calculations for a circular hollow Bragg fiber at 1550 nm. A cylindrical
Bessel transfer calculation matches the tangential fields to an outgoing
Hankel wave at 26 and 40 decimal digits. A quadratic radial finite element
calculation uses a stretched exterior and computes leakage from the
outward flux at the final ring. The raw complex index is also returned.

.. literalinclude:: ../../examples/hollow_fiber_precision.py
   :language: python

The reference TE01 attenuation is about 0.00126818926 dB/km. Compare
the two finest levels and vary PML thickness and strength separately.
The default check requires agreement in the real index within 1e-6 and
in the signed attenuation within 5 percent. Tighten the thresholds for
precision work. Keep the same branch throughout. This check covers a
lossless concentric stack with a vacuum bore. Capillary rings, roughness,
material absorption and general 2D modes need separate evidence.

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

Qualifying hollow-core leakage
------------------------------

Install the ``cad`` extra to run ``examples/nested_fiber_precision.py``.
The example uses a quarter cross section of a six-tube fiber. Each tube
contains a smaller hollow tube fused to the outer wall. Curved interfaces
separate air from a homogeneous glass jacket. Electric and magnetic
mirror planes select one polarization.

.. code-block:: python

   import OptiFEM as fem

   report = fem.qualify_nested_fiber(wavelength=2e-6, relative_tolerance=0.1)
   print(report["passed"], report["reasons"])
   for run in report["runs"]:
       print(run["case"], run["core_fraction"], run["loss_db_per_km"])

The coarse case compares with the medium mesh. All other changes use
the fine mesh as reference. The width test moves the absorber onset
inside the glass while keeping the mesh and outer boundary fixed.
A well-confined mode can have a small eigenproblem residual and still
show large changes in leakage. Check the signed attenuation, separation
from other candidates and sensitivity to every perturbation. A failed
study leaves the loss unqualified. A pass covers only the tested changes.
Repeat with higher element order and more candidate modes before using
the result. This model excludes absorption, roughness and bend loss.
