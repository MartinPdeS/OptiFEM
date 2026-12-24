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
