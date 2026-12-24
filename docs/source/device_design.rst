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
