Steady multiphysics
===================

Use one mesh to solve an electrical or thermal boundary problem and
evaluate the optical modes of the biased cross section. The static solvers
support linear and quadratic triangles and tetrahedra. The optical step
uses a two-dimensional cross section. All values use SI units.

Start with :doc:`a resistor <gallery/2D/joule_heat>` or
:doc:`a finite electrode <gallery/2D/patterned_electrode>`.

One mesh for the entire calculation
-----------------------------------

The following test uses a conducting rectangle with illustrative constant
coefficients. The transverse dimensions are 2 µm by 1 µm. Opposite
electrodes differ by 5 V. The lower surface is held at 300 K.

.. code-block:: python

   import OptiFEM as fem

   material = fem.MultiphysicsMaterial(
       optical=1.5,
       thermal=fem.ThermalProperties(
           conductivity=2, thermo_optic_coefficient=1e-4,
           reference_temperature=300,
       ),
       electrical=fem.ElectricalProperties(conductivity=4),
   )
   guide = fem.Waveguide(size=(2e-6, 1e-6), background=material, resolution=24)
   section = guide.mesh()
   current = fem.CurrentSolver(mesh=section)
   current.set_voltage(boundary="x_min", voltage=5)
   current.set_voltage(boundary="x_max", voltage=0)
   bias = current.solve()

   heat = fem.ThermalSolver(mesh=section)
   heat.set_temperature(boundary="y_min", temperature=300)
   heat.add_joule_heating(current=bias)
   temperature = heat.solve()
   print(bias.dissipated_power, -temperature.reactions.sum())  # W/m
   print(temperature.temperature.max())  # K

   settings = dict(wavelength=1550e-9, target_index=1.45, order=2)
   cold = section.solve(**settings)
   hot = section.solve(temperature=temperature, **settings)
   print((hot.effective_indices - cold.effective_indices).real)

A single isolated branch is assumed here. Use :func:`OptiFEM.track_modes`
before differencing near a crossing. Setting the optical order to two
leaves the static mesh unchanged. Reuse the same section for all fields.
If a mesh changes, solve the static problems again. The solver rejects
transfers between different coordinates or connectivity.

Boundary conventions
--------------------

The scalar equation is minus the divergence of a positive coefficient
times the gradient of the unknown, equal to a volume source. The flux
is the negative coefficient times that gradient. Static coefficients are
isotropic. Supply a constant, an array in cell order, a mapping from
region names or material properties on a WaveguideMesh.

.. list-table::
   :header-rows: 1

   * - Solver
     - Unknown
     - Input coefficient
     - Volume source
     - Flux
   * - ThermalSolver
     - K
     - W/(m K)
     - W/m³
     - W/m²
   * - ElectrostaticSolver
     - V
     - Static relative permittivity
     - C/m³
     - C/m²
   * - CurrentSolver
     - V
     - S/m
     - A/m³
     - A/m²

* ``set_dirichlet(boundary=..., value=...)`` fixes nodal values. A
  vector follows sorted unique node indices. Prescribing different
  values at a shared corner raises an error.
* ``set_neumann(boundary=..., flux=...)`` sets a positive **inward**
  flux. Unspecified facets have zero flux.
* ``set_robin(boundary=..., coefficient=h, ambient=u0)`` sets an
  **outward** flux of h times the difference between the solution and
  u0. For convection h is in W/(m² K). See the
  :doc:`three-dimensional slab <gallery/3D/thermal_slab>`.
* Select exterior facets with ``"all"``, an axis face such as ``"y_min"``,
  an integer vector of facet indices or a Boolean mask. A flux vector
  follows the facet selection order. The most recent flux or Robin
  setting replaces the previous one on those facets. Dirichlet nodes
  remain fixed. Each disconnected component needs a fixed value or a
  positive Robin term to remove its arbitrary additive constant.
* ``add_source`` accumulates a density across the whole mesh or a named
  region. An array follows selected cell order. Boundary reactions are
  positive into the domain. Totals in 2D are per axial meter.

Electrical and thermal response
--------------------------------

Use the :doc:`electrostatic capacitor <gallery/2D/capacitor_field>` model
for dielectric bias. Static relative permittivity is independent of the
optical index. For a resistive path, use CurrentSolver with strictly
positive DC conductivity throughout the modeled conductor. Insulated
surfaces have zero normal current. The electrical field equals minus the
gradient of the potential. The integrated DC source is the conductivity
times the integral of the squared gradient in each element. The thermal
solver distributes that energy as a cellwise constant density.

The :doc:`heated strip <gallery/2D/thermo_optic>` uses the element mean
temperature to shift the index by dn/dT times the change from the
reference temperature. For a real positive symmetric optical tensor this
shifts every principal index equally. The optical axes stay fixed.

For electro-optic media, supply the Pockels tensor in m/V in lab axes.
The :doc:`voltage sweep <gallery/2D/pockels_sweep>` contracts the last
index of this tensor with the applied DC field. The product adds to the
inverse relative optical permittivity after the thermal shift. A 6 by 3
table has rows xx, yy, zz, yz, xz, xy with no shear factors. A 3 by 3 by 3
array must be symmetric in its first two indices. Rotate coefficients into
the mesh frame before solving. Field inputs may be a static electrical
solution, a uniform xy or xyz vector, or one such vector per triangle.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   response = np.zeros((6, 3))
   response[1, 0] = 30e-12  # m/V
   medium = fem.MultiphysicsMaterial(
       optical=1.5,
       electrical=fem.ElectricalProperties(relative_permittivity=3, pockels=response),
   )
   section = fem.Waveguide(size=(2e-6, 1e-6), background=medium, resolution=12).mesh()
   electrodes = fem.ElectrostaticSolver(mesh=section)
   electrodes.set_voltage(boundary="x_min", voltage=2)
   electrodes.set_voltage(boundary="x_max", voltage=0)
   field = electrodes.solve()
   modes = section.solve(wavelength=1550e-9, target_index=1.45, order=2, electric_field=field)
   print(modes.effective_indices)

Use ``section.permittivity(...)`` to inspect the biased tensor before
solving. Ordinary materials without the relevant coupling stay unchanged.
Use ``result.plot()`` for a nodal temperature or potential and
``result.plot(quantity="field")`` for electric field magnitude. Other
quantities include ``"flux"`` and ``"joule_heating"``. Three-dimensional
plots display exterior faces. Field gradients are sampled at reference
element barycenters.

Limits
------

The calculation is steady and one-way. Electrical conductivity, thermal
conductivity and geometry remain fixed. The model omits optical absorption
feedback, thermal expansion and mechanical stress. The same-mesh transfer
does not project 3D fields onto 2D cross sections. Treat sharp electrode
corners with care as peak fields can depend strongly on mesh resolution.
Use measured coefficients for your wavelength, temperature and orientation.

Repeated loads on one mesh
--------------------------

When only source terms or prescribed values change, request
``solver.solve(reuse=True)`` on the same steady solver. Each call
assembles the load and constrained system. OptiFEM retains a single
factorization or preconditioner while the mesh, material coefficients,
fixed nodes, Robin coefficients and solver settings match. Calling
``solve()`` with the default reuse setting clears retained state.

For conjugate gradients use ``solver.solve(backend="cpu", reuse=True)``.
The previous field supplies a starting guess even when conductivity
changes. Electrothermal iterations use this automatically and can
reuse the heat matrix while updating the DC conductivity. CPU float64
CG selects algebraic multigrid at 10,000 nodes, with Jacobi below that
threshold. Set ``preconditioner="jacobi"`` or ``preconditioner="amg"``
to compare on your own model. Setup cost and convergence depend on
geometry and coefficient contrast.
