Photonic bands and thermal feedback
===================================

Start with :doc:`an absorbing inclusion <gallery/3D/thermal_feedback>`.
Light heats the inclusion. A temperature rise changes its refractive
index and expands the surrounding solid. Even a small index change can
matter when a device operates near a resonance.

Close the loop
--------------

``solve_photothermal`` calls the 3D edge-element scattering solver with
a plane wave. It multiplies each cell's absorption cross section by the
incident irradiance, then divides the power by the cell volume. The
result is a volumetric heat source in W/m³. The thermal solve excludes
the PML and holds all six faces at the bath temperature. Fit the inner
PML planes to tetrahedron faces.

With expansion enabled, an isotropic elastic solid fills the physical
domain. Its default clamp is the lower z face. On each pass the updated
real index is the bath index plus ``thermo_optic * ΔT`` and
``strain_optic * div(displacement)``. Thermal conductivity changes as
``k_bath * (1 + thermal_slope * ΔT)``. The imaginary index and geometry
stay fixed. Use zero feedback coefficients in the host if only the
inclusion changes. A full photoelastic tensor or a moving boundary
would require a different material response.

Inspect ``result.defects`` for the maximum absolute index and fractional
conductivity updates. Check heat balance against absorbed power, then
vary optical spacing and PML thickness independently. Iteration
convergence alone cannot establish spatial accuracy.

Connect your own physics
------------------------

:doc:`Compare two nonlinear methods <gallery/extra/coupled_newton>`
on a heater whose resistance increases with temperature. Each named
response reads the current fields, previous accepted fields, end time
and step size. Return the target value in the same units. The solver
forms the residual by subtracting the current field. Give complex
unknowns complex starting values.

* Segregated iteration exposes each damped update to the next response.
  Reduce relaxation if updates alternate in sign.
* Newton evaluates all responses at a common state and solves a dense
  finite-difference Jacobian. Use it for small systems with at most
  256 real degrees of freedom, counting complex unknowns twice.
* ``state.history`` records each maximum absolute field update divided by
  its absolute plus relative tolerance. All entries must reach one or less.
* For :doc:`transients <gallery/extra/adaptive_heater>`, write a first-order
  implicit update. Step doubling accepts the two-half-step result and
  retries rejected steps from the previous state. Keep callbacks free of
  irreversible changes.

Pass ``meshes={"temperature": thermal_mesh, "wave": optical_mesh}`` to
``CoupledSystem`` to map nodal fields automatically at each response.
The meshes must cover the same region with linear triangles or tetrahedra.
For integrated loads, :doc:`use the transpose map <gallery/2D/mesh_exchange>`
to preserve discrete work and total power. Convert densities to integrated
loads before this operation.

Choose the electromagnetic model
---------------------------------

* :doc:`Bloch bands <gallery/2D/bragg_bands>` use matching rectangular
  seams with phase exp(i k L). Frequencies are sorted at each wavevector,
  so degeneracies can exchange mode identities. A gap on one path is
  insufficient evidence of an omnidirectional gap.
* :doc:`Sealed cavities <gallery/2D/lossy_cavity>` use conducting walls
  and the exp(−iωt) convention. Q equals −Re(f)/(2 Im(f)) for a decaying
  mode. Only material loss is included. These dense, invariant-z
  eigenproblems accept up to 1,600 P1 nodes and fixed permittivity.
* :doc:`Rotate an optical tensor <gallery/2D/birefringent_cell>` with Hz
  polarization. The stiffness uses the rotated inverse in-plane tensor.
* :doc:`Excite a guided mode <gallery/2D/mode_converter>` with
  ``PlanarMaxwell.ports``. The Ez solver uses the transverse eigenbasis
  on both ends, including evanescent waves in the radiation condition.
  Leave straight, lossless leads at both ports. The output S matrix
  includes every propagating mode, ordered by decreasing propagation
  constant on the left followed by the right. Check convergence of
  both the channel count and the complex reflection amplitude.
* :doc:`Connect modal ports <gallery/2D/modal_network>` at a common
  frequency using matched power normalization, phase and ordering.
  Increase the number of propagating modes to check truncation.
* :doc:`Drude–Lorentz dispersion <gallery/extra/metal_dispersion>`
  supplies permittivity at each real wavelength. Compare a
  :doc:`dispersive film <gallery/3D/resonant_film>` with the exact slab response.
* :doc:`Steer an array <gallery/extra/dipole_array>` with the far-field
  transform of integrated electric polarization. The 3D scattering
  solver already integrates the equivalent sources over its volume.

Optional comparisons
--------------------

Run ``validation/optical_ecosystem.py`` with PyMieSim, PyOptik and
SuPyMode installed. It compares a fitted sphere to Mie cross sections,
uses silica dispersion and checks nine scaled waveguide sections with
a finite-difference propagation solver. The uniform window isolates
boundary placement from interface discretization. In the example run,
sphere scattering and absorption differed by 2.45% and 1.36%.

``validation/compare.py`` compares a fiber with PyFiberModes and a
diffusion slab with MomentRT. These scripts use optional packages.
The engine and gallery run without them.
