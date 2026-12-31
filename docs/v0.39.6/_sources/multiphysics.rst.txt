Steady multiphysics
===================

Use one mesh to solve an electrical or thermal boundary problem and
evaluate the optical modes of the biased cross section. The static solvers
support linear and quadratic triangles and tetrahedra. The optical step
uses a two-dimensional cross section. All values use SI units.

Start with :doc:`a resistor <gallery/2D/joule_heat>` or
:doc:`a finite electrode <gallery/2D/patterned_electrode>`.

Working with quantities
-----------------------

Install the optional ``OptiFEM[units]`` extra to pass Pint quantities
at the solver interfaces. Plain magnitudes keep their documented SI
meaning. The following slab has a temperature rise of 50 K.

.. code-block:: python

   import OptiFEM as fem
   import pint

   u = pint.UnitRegistry()
   mesh = fem.rectangle_mesh(size=[1, 1] * u.cm, shape=(4, 4))
   heat = fem.ThermalSolver(mesh=mesh, conductivity=2 * u.W / u.m / u.K)
   heat.set_temperature(boundary="x_min", temperature=u.Quantity(20, "degC"))
   heat.set_neumann(boundary="x_max", flux=1 * u.W / u.cm**2)
   temperature = heat.solve().temperature
   print(temperature.min(), temperature.max())  # K

Thermal conductivity uses W/(m K), volumetric heat capacity J/(m³ K),
and volumetric heating W/m³. An imposed heat flux uses W/m² even in
a planar model. Use kelvin or delta degrees for temperature differences.
Electrical conductivity uses S/m. Electrostatic permittivity is relative,
while the planar magnetostatic solver expects absolute permeability in H/m.

Other supported inputs include elastic moduli and tractions in Pa,
nodal loads in N for solids, dynamic viscosity in Pa s, flow speeds in
m/s, acoustic frequencies in Hz, carrier mobility in m²/(V s), and
optical lengths in m. Use integrated nodal forces per depth in N/m
for planar flow. Reduced Bloch coordinates are dimensionless.
See :doc:`vector` for dimensioned nodal integration and :doc:`design`
for numerical derivatives with units.

Solver arrays generally contain SI magnitudes. Explicitly attach their
documented units before subsequent quantity arithmetic. Low-level assembly
and arbitrary callback arithmetic have no automatic dimensional inference.
Keep logarithmic attenuation in the documented numeric dB/m convention.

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


Variable viscosity and moving walls
-----------------------------------

Pass a ``FlowClosure`` to ``laminar_flow`` or ``flow_cell``. The stress
uses twice the symmetric strain rate times the local viscosity.
The Carreau scale is a relaxation time in seconds. The algebraic
``mixing_length`` closure takes a length in metres. For transient
tetrahedra, ``smagorinsky`` and ``wale`` take dimensionless constants and use the
cube root of the cell volume as its filter width. These are local
models without transport equations or wall functions. Check wall
resolution, time steps and sensitivity to the supplied coefficients.
Manufactured shear verifies stress evaluation only. The wall-adapting
local eddy viscosity model (WALE) uses the traceless symmetric part of
the square of the velocity gradient. For simple shear this term vanishes.
To compare both models, run the same transient problem with
``closure=fem.FlowClosure(model="wale", scale=0.5)`` and
``closure=fem.FlowClosure(model="smagorinsky", scale=0.15)``.
Inspect ``effective_viscosity`` on the returned flow state.

Run ``python examples/sliding_lid.py`` to couple a tangential lid to
a shear-thinning cavity. The fluid reaction enters a single structural
mode implicitly. The perimeter stays fixed and the wall cannot move
normally. ``suspension_step`` advances polydisperse spheres with pairwise
elastic repulsion and Stokes drag, returning the opposite drag to the
mesh nodes. It treats particles as points for fluid coupling. Use small
particle Reynolds numbers and dilute systems. The model omits wall
contact, lubrication and excluded fluid volume.


For normal wall motion, run ``python examples/compliant_roof.py``.
``compliant_channel_step`` solves for a single elastic amplitude with
fluid reaction projected onto its displacement shape. Pass the original
mesh each step and carry forward velocity, amplitude and speed. Specify
the mode throughout the volume and keep the pressure outlet fixed.
The fluid solver uses the velocity relative to the moving mesh in
convection and physical velocity for the boundary data. For prescribed
motion use ``laminar_flow`` with the new mesh and ``previous_points``.
Neither formulation changes connectivity. Monitor minimum clearance
and element quality as the wall deforms.

Fluid and particle experiments
------------------------------

Run the scripts below from the engine checkout. Inputs use metres,
seconds, kilograms and kelvin. Refine both space and time before
interpreting the response of a new device.

* ``examples/brownian_suspension.py`` injects three different diameters.
  Carry the same random generator, particle state and fluid velocity
  between calls to ``suspension_step``. Drag and thermal kicks transfer
  opposite impulses to the fluid. ``particle_force`` supplies an external
  force in newtons from a standing wave or an imposed gradient of
  squared RMS electric field. These small-particle approximations
  assume prescribed fields.
* ``examples/flexible_membrane.py`` advances a tensioned triangular roof
  with ``membrane_step``. The rim is fixed and aligned columns deform
  with the roof. Check force imbalance and clearance at each step.
  The dense membrane solve suits small surfaces.
* ``examples/droplet_relaxation.py`` advances a periodic diffuse interface
  with ``droplet_step``. The example uses common viscosity and density. Check
  mean phase conservation and resolve the interface across several
  cells. Wall wetting and contact angles are outside this model.

For steady developed flow between smooth parallel walls, pass
``model="sst"`` to ``turbulent_channel``. The
`Menter SST-2003m formulation <https://tmbwg.github.io/turbmodels/sst.html>`_
uses a separate wall-normal transport grid. Double ``intervals`` to
check the bulk velocity independently of the display grid. The tests
compare with channel DNS at friction Reynolds numbers near 543 and
1001. This comparison covers mean flow only.

Turbulent channel heating
-------------------------

With equal heat flux into both walls, the bulk temperature rise is
twice the flux times channel length divided by density, specific heat,
bulk speed and full height. The wall profile integrates the transverse
energy balance using molecular plus eddy conductivity. The velocity-weighted
inlet mean fixes the temperature offset. For example, cool a 10 mm gap
over a 40 mm length and check power per metre of span.

.. code-block:: python

    import numpy as np
    import OptiFEM as fem

    mesh = fem.rectangle_mesh(size=(0.04, 0.01), shape=(40, 100))
    result = fem.turbulent_channel(
        mesh=mesh, model="sst", friction_reynolds=550,
        viscosity=0.001, density=1000, heat_capacity=4180,
        conductivity=0.6, turbulent_prandtl=0.85,
        wall_flux=-40000, inlet_bulk=340,
    )
    extracted = 1000 * 4180 * result["bulk"] * 0.01 * (340 - result["outlet_bulk"])
    np.testing.assert_allclose(extracted, 3200)
    print(result["outlet_wall"], result["nusselt"])

The Nusselt number uses twice the full gap as hydraulic diameter.
Both the thermal and momentum profiles assume developed flow. This
energy check does not validate the eddy diffusivity against experiments.

Thermal transitions
-------------------

``OptiFEM.materials.thermal_transition`` returns the liquid fraction,
conductivity multiplier and additional volumetric heat capacity for
a step from ``previous`` to ``temperature`` in kelvin. Use the same
previous accepted temperature throughout a nonlinear iteration.
``time`` and ``relaxation_time`` are seconds. For a 6 K interval
centred on 298 K, a complete crossing stores 8 MJ/m³ in this example.

.. code-block:: python

    from OptiFEM.materials import thermal_transition

    fraction, factor, extra = thermal_transition(
        previous=294, temperature=302, time=100e-9,
        midpoint=298, width=6, latent_heat=8e6, hot_ratio=1.6,
        relaxation_time=60e-9, relaxed_ratio=0.8,
    )
    print(fraction, factor, extra * (302 - 294))

Coupled fluid models
--------------------

For segregated SST transport, call ``sst_step`` with the previous mean
velocity, turbulent kinetic energy, specific dissipation and nodal
wall distances. Supply resolved wall and inlet values at fixed nodes.
Pass the returned closure into the next ``laminar_flow`` step and
advance both turbulence arrays. The eddy viscosity uses lagged data.
Check wall resolution, positivity and convergence of the outer iteration.
The homogeneous decay test does not establish accuracy on separated
flows. The channel DNS comparison applies to the dedicated channel solver.

For multiple structural modes, ``modal_wall_step`` takes full generalized
mass, damping and stiffness matrices and a mesh extension for every
mode. Fluid reactions project onto the modes at every coupling iteration.
This assumes a linear modal basis and preserved connectivity. The test
checks the force balance of two independent roof shapes.

For unequal fluid properties pass ``density=(1000, 1100)`` and
``viscosity=(0.001, 0.002)`` to ``droplet_step`` in kg/m³ and Pa s.
Entries correspond to order parameters -1 and +1. The periodic solver
uses a diffusive mass flux in the momentum equation, explicit viscous
stress and a variable-density pressure projection. See
`Abels, Garcke and Grün <https://arxiv.org/abs/1104.1336>`_ for the
continuum model. Resolve the interface and reduce the step for increased
contrast. Tests check conservation and projected divergence for smooth
initial conditions. No high density ratio or breakup accuracy is claimed.

Optical acquisition
-------------------

``cytometer`` computes power at path sample times and photoelectrons
integrated between successive samples. It integrates the unpolarized
Mie angular intensity over an annulus. The cutoff and downward
recurrence follow standard
`Mie algorithms <https://miepython.readthedocs.io/en/latest/07_algorithm.html>`_.
The input wavelength is the vacuum wavelength. Independent spheres
in a lossless medium receive a Gaussian beam along Y. Repeat at a
smaller sampling interval to resolve pulses. Absolute detector response
requires experimental calibration.

.. code-block:: python

   import OptiFEM as fem

   flow = fem.sheath_study(sample_rate=2e-12, sheath_rates=[1.5e-12, 1.5e-12], steps=400)
   signal = fem.cytometer(paths=flow["paths"], diameter=1e-6, wavelength=488e-9,
                          particle_index=1.59, power=1e-3, angle=(2, 15))
   print("Peak power (nW)", 1e9 * signal["power"].max())
   print("Recorded photoelectrons", signal["counts"].sum())

To drive particle motion, pass solved peak pressure or RMS potential
to ``particle_force_density`` and feed the result into ``trace_particles``
as ``force_density``. Pressure uses the compressibility term of the
`Gor'kov potential <https://backend.orbit.dtu.dk/ws/portalfiles/portal/4294818/Bruus.pdf>`_
for density-matched particles. DEP uses volume-weighted recovery of
squared field strength before differentiating it. Electrode edges
need local refinement. Neither force includes particle feedback.
