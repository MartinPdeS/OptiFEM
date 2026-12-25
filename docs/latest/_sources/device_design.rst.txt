Device design and verification
==============================

Start with the :doc:`heated ring <gallery/3D/heated_ring>` for fast thermal
and fabrication sweeps. For optical fields, choose a boundary condition
that matches the device. A closed box, a periodic cell and a driven
waveguide answer different questions.

Build a fitted mesh
-------------------

Install the optional **cad** extra for Gmsh. Use model units for CAD
coordinates and check the scale of imported STEP solids. The mesher
returns metres. This example resolves the gap between a ring and a bus.

.. code-block:: python

    import OptiFEM as fem

    ring = fem.Microring(radius=1e-6, gap=300e-9)
    with fem.CAD() as cad:
        mesh = cad.ring_mesh(ring=ring, spacing=320e-9, gap_intervals=2)
    print(mesh.region_names, len(mesh.cells))

The CAD mesh includes the host, ring and straight guide. The faster
``ring.study()`` uses a separate annular heat mesh with an isothermal
bottom and insulated sides. Its optical model uses fixed effective and
group indices and exponential coupling. Calibrate these quantities for
the actual cross section before interpreting a gap optimum.

Choose a field model
--------------------

* :doc:`Cavity loss <gallery/3D/vector_cavity>` uses an edge-element
  Maxwell eigenproblem. Inspect the residual and refine the mesh.
  Above 240 unknowns the shift-invert calculation needs the **scipy**
  extra. Complex permittivity is evaluated at a fixed frequency.
  For an open domain, vary the absorbing layer thickness, stretch
  and mesh independently before assigning a radiative quality factor.
* Set ``wavevector`` in radians per metre on a box with matching opposite
  triangulations to compute a Bloch spectrum. Verify both transverse
  polarizations in the empty lattice before inserting a dielectric.
* :doc:`Straight guide <gallery/3D/guided_volume>` uses two homogeneous,
  lossless port sections and conducting side walls. Monitor reflection
  as well as total power. The transverse eigensystem is dense.
* :doc:`Planar optimization <gallery/2D/port_topology>` targets modal
  power with a reciprocal adjoint. Channel indices must represent the
  same modes over the band. Keep the port sections fixed. Use the
  checkpoint callback to save raw variables for restarting.
* For localized sources, place a dipole strictly inside one tetrahedron.
  Check convergence away from the singular source. The Gaussian sheet
  radiates in both directions. Second harmonic generation assumes an
  undepleted pump. Single-mode pulse propagation with
  ``propagate_envelope`` uses a periodic time window. Check both the
  step length and the window before interpreting delayed Raman response.

Thermal and mechanical limits
-----------------------------

``EnthalpyHeat`` advances temperature with backward Euler. Test the
time step and melting transition width separately. Contact links use
nodal conductances, so distribute the interface conductance by area.
``laminar_flow`` solves steady incompressible flow with optional buoyancy.
Pass ``previous`` and ``dt`` to advance one implicit step. A named outlet
sets natural zero traction for the vector Laplacian and pressure terms.
With no outlet, prescribe balanced exterior velocities and use the pinned
pressure as the gauge.
Pass cell averages of its velocity into the heat solve for advection.
Check mass balance and refine high-gradient boundary layers.

``ElasticSolid.finite_strain`` uses a compressible neo-Hookean material.
Its optional plane contact allows a small penetration controlled by the
penalty. Check sensitivity to that penalty. Linear buckling factors scale
the supplied prestress and do not predict post-buckling motion.

Repeatable checks
-----------------

Run ``python validation/reference_cases.py > references.json`` from
the engine checkout. The report lists the measured value, analytical
reference, relative error and acceptance threshold for each of ten
settings in ten families. These cover DC power, electric field, heat
flux, variable capacity, Couette flow, axial stretch, ring temperature,
critical coupling, cavity frequency and periodic dispersion.

For repeated real positive definite systems, partition the free degrees
of freedom and reuse a ``SchwarzSolver``. Measure residuals, solve time
and factor memory against a direct solve. An optional MPI communicator
distributes local factorizations. Each rank still holds the global
matrix and vectors.

Bounded inverse design
----------------------

Use ``optimize_design`` when a model provides both loss and derivatives.
It minimizes the largest sampled loss across nominal and perturbed designs.
Each row of ``offsets`` is an additive manufacturing error in the original
parameter units. The optimizer shrinks the admissible box so that every
scenario remains feasible. Here a positive 20 nm process bias shifts the
best nominal width from 600 nm to 590 nm.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   target = 600e-9  # m
   scale = 100e-9  # m

   def mismatch(width):
       error = (width - target) / scale
       return float(error @ error), 2 * error / scale

   design = fem.optimize_design(
       evaluate=mismatch,
       initial=[550e-9],
       bounds=[[400e-9, 800e-9]],
       offsets=[[20e-9]],
   )
   print(design.parameters * 1e9, design.cases, design.status)

The method uses projected limited-memory BFGS with backtracking.
Inspect the termination reason. At a tie, the worst-case envelope may
have a corner where the line search stalls. The accepted history and each
final scenario loss remain available. Neither global optimality nor
robustness between sampled scenarios follows from this calculation.

For a filtered topology problem, connect a configured ``PortOptimizer``
to the same method. Its first two outputs are loss and gradient. Starting
from a feasible fill vector ``seed``, use

.. code-block:: python

   result = fem.optimize_design(
       evaluate=lambda x: model.evaluate(variables=x)[:2],
       initial=seed,
       bounds=np.tile([0., 1.], (len(seed), 1)),
       iterations=12,
   )

For a custom discrete system F(u,p) = 0, ``adjoint_gradient`` accepts
the state derivative, an adjoint solve and a residual pullback. With
dJ = Re(gᴴ du), solve F_uᴴ λ = g and subtract Re(F_pᴴ λ) from the
explicit derivative. This needs one adjoint solve per scalar objective.
A nonsymmetric complex system requires the conjugate transpose.

For linear scalar triangles and tetrahedra, ``shape_gradient`` returns
the nodal contribution from the volume residual, including its minus sign.
Contract this array with a coordinate velocity to differentiate with
respect to a shape parameter. Keep connectivity fixed. Include explicit
objective, boundary and spatial material derivatives separately. Verify
the signed derivative with a centered difference before optimizing.

Assembly exchange
-----------------

With the optional CAD extra, build solids using ``profile`` and
``extrude``, ``sweep`` or ``revolve``. Check separate parts for shared
volume before fragmenting the geometry for meshing.

.. code-block:: python

   with fem.CAD(unit=1e-6) as cad:
       first = cad.occ.addBox(0, 0, 0, 2, 1, 1)
       second = cad.occ.addBox(1.5, 0, 0, 2, 1, 1)
       print(cad.interferences(groups=[[first], [second]]))  # 0.5 µm³
       cad.export_step(path="assembly.step")

Each group must contain solids with disjoint interiors. Touching faces
do not count as overlap. Export scales a temporary copy to millimetres
and leaves the live geometry unchanged. Import with ``CAD(unit=1e-3)``
to recover the physical scale. STEP carries geometry only.

Coherent excitation and manufacturing tolerances
-------------------------------------------------

Run ``python examples/port_converter.py`` to combine incident modes with
a phase difference. The output is the complex scattering matrix times
the input vector. Square magnitudes after summing amplitudes. Signed offsets
in ``reference_planes`` apply phase shifts to both ends of each coefficient,
preserving power in lossless leads.

Set ``aggregation="worst"`` on ``PortOptimizer`` and include zero in
``variations`` to optimize against the worst sampled permittivity offset
including the nominal design. The active gradient can switch at ties.
The fill constraint applies to the filtered design area.

Run ``python examples/goal_refinement.py`` for a scalar sensor integral.
The adjoint uses a uniformly enriched space, so reserve memory for a
second mesh. The sum of signed indicators estimates the discrete change
on that mesh, not a bound on continuum error. The example uses insulated
faces and a positive volumetric sink and transfers each cell's data to
its children.

From ports to circuits
----------------------

Run ``python examples/photonic_circuit.py`` from the checkout. Two identical
FEM sections share a matched 400 nm guide. At each wavelength the example
connects the two forward modes to their counterparts and checks conservation
of the incoming power. Match mode order, phase conventions and normalization
before combining different components. ``connect_ports`` numbers ports across
the concatenated components from zero. The last propagation axis has one
reciprocal complex transmission per link.

To compare designs, give ``robust_front`` losses ordered by design, scenario
and objective. It rejects designs with any positive constraint violation
and returns nondominated indices, worst losses and the responsible scenarios.
Different objectives can reach their worst values in different scenarios.

Radiation pressure
------------------

After a plane-wave solve, call ``result.radiation_force(irradiance=1000)``
for the total Cartesian force in newtons at 1000 W/m². The solver subtracts
the direction-weighted scattered power divided by the host phase speed from the incident
momentum removed by extinction, using the host index times power divided by
the vacuum speed of light. This gives a net force over all objects.
Check the optical theorem and refine the mesh and angular quadrature.
The optional PyMieSim sphere comparison in ``validation/optical_ecosystem.py``
checks the axial force against the radiation pressure efficiency times
geometric area at a 10% relative tolerance.

Call ``result.axial_torque(irradiance=1000)`` for the net torque about the
incident axis through the coordinate origin, in N m. The method sums
`azimuthal momentum channels <https://pmc.ncbi.nlm.nih.gov/articles/PMC4165981/>`_
in a rotating basis. The incident mean helicity multiplies absorbed plus
scattered power. A forward-amplitude correction accounts for differential
extinction of mixed helicities.
A large optical balance defect can make these estimates disagree. Double
the angular order to check aliasing, especially for off-axis particles.

From a particle cluster to heating
----------------------------------

Run ``python validation/suspension.py --spot spot.ofem`` with PackLab,
PyOptik, PyMieSim, MomentRT and the CAD mesher installed. Omit ``--spot``
and choose a different output file for uniform illumination. Open each
file in Studio to compare the temperature and integrated heat source.

This demonstration uses one aligned two-particle RSA realization, a
silica real index with an imposed imaginary part of 0.002, and dilute
independent clusters. PyMieSim supplies isolated-particle comparisons.
The cluster field supplies optical coefficients for P1 transport, which
retains only the first angular moment of the phase function. The thermal
transfer conserves total absorbed power. The optical balance defect varies
nonmonotonically under refinement, so the resulting temperature remains
exploratory. Test more resolutions and average over orientations and
realizations before interpreting it as an ensemble prediction.

Replay a dimensioned solid
--------------------------

Use a fresh optional Gmsh context for each design. The same parameter can
drive multiple sketch vertices. The support lookup fails if the face
splits or the named solid disappears.

.. code-block:: python

    from OptiFEM import CAD

    features = [
        dict(name="plate", op="box", origin=[0, 0, 0], size=[2, 1, "$height"]),
        dict(name="tool", op="cylinder", origin=[1, 0.5, -0.1],
             vector=[0, 0, 2], radius=0.2),
        dict(name="part", op="difference", inputs=["plate", "tool"]),
    ]
    for height in (0.4, 0.8):
        with CAD(unit=1e-3) as cad:
            regions, faces = cad.replay(
                features=features, parameters={"height": height},
                faces={"sink": ("part", "+z")},
            )
            print(height, "mm", cad.occ.getMass(2, faces["sink"]), "mm²")

The live OCC tags are valid until the topology changes. Resolve them
again in the next build. Mirror keeps its source. Pattern and Boolean
operations consume their inputs.

Polarization and fabrication
-----------------------------

Run ``python examples/polarization_rotator.py`` to compare four fabrication
tolerances. ``retarder`` takes radians. ``mueller_matrix`` uses the Stokes
ordering I, Q, U, V with V twice the imaginary part of the conjugate of
the first electric component times the second. The scattering adapter
``scattering_polarimetry`` solves opposite circular illuminations with one
observation frame. Its Jones rows use polar and azimuthal components.
Integrate the outgoing intensity with the returned solid-angle weights.

Power transfer across meshes
-----------------------------

Run ``python examples/thermal_transfer.py`` with a 1 mW source. A
``FieldTransfer`` interpolates from source to target. Its
``conservative_density`` operation moves a density in the reverse direction
using lumped masses and the transposed interpolation. The integrated load
and its first moments are preserved. Compare peak temperature on several
meshes because conservation alone does not ensure local accuracy.

For coupled solves, specify ``conservative=[("light", "heat")]`` in
``CoupledSystem`` to deposit the light output on the thermal mesh. Each
optical node must lie within that mesh. Reuse prepared maps for repeated
loads. Run ``python validation/transfer_scaling.py`` to time preparation
and application separately.


Pulse propagation and particle forces
--------------------------------------

Use ``yee_pulse`` for lossless, nonmagnetic periodic media. A current
source can excite many frequencies in a single run. Here a uniform sheet
launches waves along x. The electric field trace starts at time zero.

.. code-block:: python

    import numpy as np
    import OptiFEM as fem

    current = np.zeros((96, 4, 4, 3))  # A/m²
    current[12, :, :, 1] = 1
    pulse = np.exp(-((np.arange(128) - 25) / 7)**2)
    result = fem.yee_pulse(
        spacing=30e-9, permittivity=np.ones(current.shape[:3]),
        steps=128, current=current, waveform=pulse, probes=[(40, 0, 0, 1)],
    )
    print(result["dt"], result["traces"][:, 0])

Use the probe spectrum only within the temporal and spatial resolution
of the grid. The periodic boundaries return outgoing waves. For isolated
scatterers use ``solve_scattering_3d`` with absorbing layers instead.

Pass integer ``particles`` labels per tetrahedron, zero in the host and a
positive ID for each separate inclusion. Keep at least one layer of host
elements around each particle. The returned ``particle_forces`` use a
volume integral of the Maxwell stress in that layer, in N for 1 W/m².
Check each force under refinement and compare their sum with
``radiation_force(irradiance=1)``. Cancellation can hide errors in one
particle even if the net force is accurate.

For ``verify_scattering(hp=True, ...)``, excessive optical power imbalance
triggers local second order on the same grid. The two successive spacing
checks then restart. This is a global spacing study with local polynomial
enrichment. It does not estimate local errors at arbitrary orders.

In ``solve_photothermal(moving_mesh=True, ...)``, expansion moves interior
optical vertices. The absorber boundary remains fixed. Heat and mechanics
use the undeformed reference mesh. Use small displacements and inspect
``optical_mesh``. The solver rejects elements below 10% of reference volume.

Reproduce the engineering checks
---------------------------------

Run ``python validation/report.py --busbar`` with the CAD extra installed.
The HTML and JSON in ``build/validation`` include a four-hole copper bar
at 10 mV with isothermal terminals. Compare integrated power, peak
temperature and memory across three grids. Volume is checked against
the analytic solid and removed heat against electrical power.

The acoustic check uses a rigid 610 × 64 × 70 mm cavity at 342 m/s.
The sixth longitudinal mode is compared with the
`measurement by Russell, Parker and Hughes <https://www.acs.psu.edu/drussell/publications/hologram-ajp-3.pdf#page=2>`_.
The predicted frequency approaches 1682 Hz, about 16 Hz below the
measurement. Refining the axial grid cannot explain that whole difference.

Flow-cell residence times
-------------------------

Consider water between parallel no-slip walls 100 µm apart. A parabolic
profile enters at 2 mm/s peak speed. The Reynolds number based on gap
and peak speed is 0.2. The outlet is open at 400 µm. In a fully
developed channel, the centerline transit takes 200 ms. A tracer released
at 30% of the gap takes 238.10 ms.

.. code-block:: python

    import OptiFEM as fem

    mesh = fem.rectangle_mesh(size=(400e-6, 100e-6), shape=(48, 24))
    solution = fem.flow_cell(mesh=mesh, speed=0.002, viscosity=0.001, density=1000)
    paths = fem.trace_particles(
        mesh=mesh, velocity=solution["velocity"],
        seeds=[[0, 50e-6], [0, 30e-6]], duration=0.3, steps=128,
    )
    print("Transit times (ms)", 1000 * paths["stop"])
    print("Pressure drop (Pa)", solution["drop"])

For axial and transverse interval counts in a 2 to 1 ratio, the results
at fixed particle step count are as follows.

====================  =====================  ==================
Transverse intervals  Center transit (ms)    Pressure drop (Pa)
====================  =====================  ==================
6                     210.86                 0.5777
12                    202.69                 0.6182
24                    200.67                 0.6317
Analytical            200.00                 0.6400
====================  =====================  ==================

The analytical pressure drop is eight times viscosity, length and peak
speed divided by the squared gap. The numerical pressure uses the mean
over each end. The integrated flux mismatch checks conservation only.

Use ``steps=12, duration=0.32`` in ``flow_cell`` to start from rest.
Pass the same duration to ``trace_particles`` to interpolate velocity
frames in time. Refine both time grids independently. The midpoint
integrator stops at the first exterior edge, including an obstacle.
An infinite stop time means the particle was still inside at the end.
Default tracers follow the fluid without inertia or diffusion.

Set ``wall_temperature`` and ``inlet_temperature`` in kelvin for passive
heat transport, or use ``mixing=True`` for a concentration step at the
inlet. Specify diffusivity in m²/s. The scalar solver adds streamline
diffusion. Check for overshoots, especially at high cell Péclet numbers.
The prescribed fluid properties stay fixed.

Three-dimensional focusing
---------------------------

Use ``extrude_channel`` to sweep a triangular section into tetrahedra.
Holes extend through the entire depth. Set an even number of layers and
use grading above one to concentrate planes near both walls. The separate
``sheath_study`` example has two flowing side ports and one sample inlet.

.. code-block:: python

    import OptiFEM as fem

    sample_rate = 2e-12  # m³/s
    candidates = [[1.5e-12, 1.5e-12], [3e-12, 3e-12]]  # m³/s
    design = fem.design_focus(sample_rate=sample_rate, candidates=candidates,
                              target=50e-6, max_drop=2.0, level=1)
    if design["best"] is not None:
        rates = candidates[design["best"]]
        for level in range(3):
            run = fem.sheath_study(sample_rate=sample_rate, sheath_rates=rates, level=level)
            print(len(run["mesh"].cells), run["width"], "m", run["pressures"], "Pa")

The search minimizes the largest transverse miss at the detector among
feasible candidates. Pass fractional ``offsets`` to test independent inlet
perturbations. Recheck pressure and missing events after refinement.
The reported width spans detected particle centers and is undefined for
incomplete passage. It depends on seeding and differs from a dye width.

``trace_particles`` supports diameter in metres, particle and fluid density
in kg/m³, gravity in m/s² and an applied force in newtons. Stokes drag
assumes low particle Reynolds number. Temperature in kelvin enables
overdamped Brownian diffusion. Refine the time step and repeat stochastic
runs with different seeds. Particles stop at the boundary without
collisions, wall corrections or feedback into the flow.

Run ``python validation/report.py`` for three-grid checks and
``python validation/flow_scaling.py`` in a fresh process for timing and
peak memory on a uniform grid. Neither test establishes experimental accuracy.

Turbulent mean flow between parallel walls
------------------------------------------

Model a fully developed stream in a smooth 40 mm by 10 mm plane channel.
The input friction Reynolds number is based on the half-height and the
friction velocity. The pressure gradient follows from wall shear.

.. code-block:: python

    import OptiFEM as fem

    mesh = fem.rectangle_mesh(size=(0.04, 0.01), shape=(161, 41))
    result = fem.turbulent_channel(
        mesh=mesh, friction_reynolds=550, viscosity=0.001, density=1000
    )
    print(result["bulk"], "m/s", result["drop"], "Pa")
    print(result["shear"], "Pa")

Expect a bulk speed of 2.018 m/s, a 96.8 Pa pressure drop and wall shear
of 12.1 Pa. Double the friction Reynolds number at fixed geometry and
fluid properties. Both pressure drop and wall shear increase fourfold.

The solver integrates the streamwise mean momentum balance with the
`Cess eddy viscosity closure, equation 3.1 <https://www.cambridge.org/core/journals/journal-of-fluid-mechanics/article/optimisation-and-modelling-of-eddy-viscosity-in-the-resolvent-analysis-of-turbulent-channel-flows/D5C942A0BA41175B59396484EF1DCE4F>`_.
The tabulated profile is sampled at mesh nodes. Refine across the walls
to check interpolation and trajectories. The bulk speed comes from
the fine profile integral, independent of the display grid.

We compare the ratio of bulk to friction speed against the direct numerical
simulations of Lee and Moser (2015), *Journal of Fluid Mechanics* 774,
395–415. At friction Reynolds numbers
`543.496 <https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_0550_mean_prof.dat>`_
and `1000.512 <https://turbulence.oden.utexas.edu/channel2015/data/LM_Channel_1000_mean_prof.dat>`_
the model predicts 18.318 and 19.825. The reference values are 18.399
and 19.990. The regression tolerance is 2% for this observable only.

Use friction Reynolds numbers from 180 to 5200. The calculation assumes
a turbulent state. It cannot determine transition, separated wakes,
instantaneous eddies or turbulent particle dispersion. Use ``flow_cell``
for laminar obstacles, finite depth, startup and scalar transport.

.. include:: _studio_coverage.inc


Time-resolved cylinder wake
---------------------------

.. code-block:: python

   from OptiFEM.laboratory import run_experiment

   report = run_experiment(study="wake", parameters={"reynolds": 3900, "speed": 1.0})
   print(report["levels"], report["values"])
   print(report["movie"]["times"])  # seconds

The inlet speed is in m/s. Diameter is 10 mm. Viscosity follows from
the specified Reynolds number. The D2Q9 lattice uses a Smagorinsky
eddy viscosity, full-way bounce-back on a rasterized cylinder, periodic
transverse boundaries and a copied outlet. The domain spans 12 by 6
diameters. The three lattices resolve 6, 8 and 10 intervals per diameter.
The movie contains 32 signed vorticity maps in inverse seconds sampled
every 0.4 convective units on the finest grid. The mean drag uses the
same short window on each grid, starting at 19.2 convective units.

At Re = 3900, the planar array gives drag coefficients 1.669, 1.710 and
1.719. For context, the `three-dimensional DNS comparison
<https://how4.cenaero.be/sites/how4.cenaero.be/files/2025-01/AS1_Cylinder_West_0.pdf#page=14>`_
reports 1.015 for an isolated cylinder. Blockage, coarse resolution,
short averaging and missing spanwise dynamics preclude a quantitative
validation against that case. Use this experiment to study wake
dynamics and the distinction between grid sensitivity and model error.
