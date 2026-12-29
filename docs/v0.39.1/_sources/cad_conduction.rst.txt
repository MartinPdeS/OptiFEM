Thermal resistance of a bonded assembly
=======================================

Use a verified linear tetrahedral mesh in metres. Assign one positive
conductivity in W/(m K) per physical region. The two terminal temperatures
are in kelvin.

.. code-block:: python

   from OptiFEM.cad_conduction import solve_cad_conduction
   from OptiFEM.cad_verification import fit_imported_cad

   fit = fit_imported_cad(
       path="layers.step", spacing=0.0003, part_names=["base", "cap"],
       contacts=[("base", "cap")],
   )
   heat = solve_cad_conduction(
       mesh=fit.result.space, conductivity={"base": 400, "cap": 1.4},
       axis=2, start=300, end=310,
   )
   print(heat.resistance_K_W, heat.heat_W, heat.imbalance)

The minimum and maximum axis planes select complete boundary triangles.
Every face-connected component must span both terminals. Multiple paths
conduct in parallel. Shared faces assume perfect contact. Other exterior
faces are insulated. No contact resistance, radiation, convection or
internal generation is included.

A unit temperature solve avoids cancellation in reactions for small
temperature differences. The solver checks the residual, incoming and
outgoing heat and energy before scaling to the requested temperatures.
The reported heat is a positive magnitude. Compare resistance on successively
finer meshes and increase CAD curvature resolution as well. A small balance
error alone cannot establish discretization accuracy.

Optical absorption on a separate thermal mesh
---------------------------------------------

For a linear complex scalar or vector optical field, use positive quadrature
to integrate the squared magnitude and deposit power at thermal nodes.

.. code-block:: python

   from OptiFEM.absorption import absorption_load
   from OptiFEM.meshes import rectangle_mesh

   optical = rectangle_mesh(size=(1, 1), shape=(17, 12))
   thermal = rectangle_mesh(size=(1, 1), shape=(8, 7))
   x = optical.points[:, 0]
   rhs = absorption_load(optical=optical, thermal=thermal, field=x+1j, loss=3)
   assert abs(rhs.sum() - 4) < 1e-10

Use the integrated vector directly as a thermal right-hand side. Choose a
scalar or cellwise loss coefficient such that the product with squared
amplitude is in W/m³. The total is in W/m for triangles or W for tetrahedra.
Both meshes must cover the same regions with the same names. Region measures
and quadrature locations are checked. These checks cannot detect every
geometric mismatch. Partition of unity and linear reproduction preserve
total power and first moments up to roundoff. Integration over individual
target cells is approximate when the grids cross. Refine both grids until
the temperature of interest stabilizes.
