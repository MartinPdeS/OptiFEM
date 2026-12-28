Layered samples
===============

For imported solids, compare the :doc:`STEP assembly <gallery/3D/cad_assembly>`,
:doc:`machined bore <gallery/3D/cad_component>` and
:doc:`IGES heat sink <gallery/3D/cad_sink>` with their tetrahedral meshes.

The native mesher aligns grid planes with layers and axis-aligned box
faces. Local refinement bisects selected longest edges in all incident
tetrahedra. Each shared edge receives one midpoint. Sphere surfaces,
rotated solids, Boolean combinations, implicit functions and STL
surfaces are fitted by projecting nearby nodes and cutting edges at
sign changes. Intersections are shared by all incident cells.

Label zero is background. Later regions take precedence in overlaps.
If a named material loses every cell, meshing stops with the region name.
Check overlap order and resolution. A model may fill the whole background.
Check individual components separately when a material has several parts.
For example, provide absorption coefficients in ``space.region_names``
order and index them with ``space.cell_labels`` before solving.

.. literalinclude:: ../../examples/structured_sample.py
   :language: python

Local mesh control
------------------

For the sample above, add the following before constructing the mesh.

.. code-block:: python

   sample.refine_region(name="Absorber", resolution=0.1e-3, transition=0.4e-3)
   sample.refine_interface(name="Scatterer", resolution=0.08e-3, distance=0.1e-3)
   sample.refine_point(position=(0, 0, 0), resolution=0.05e-3, radius=0.2e-3)
   space = sample.mesh(resolution=0.6e-3, workers=4, optimize=1)
   print(space.quality_report())

A field specifies a target spacing in meters. The smallest target wins.
The transition width interpolates linearly toward the base spacing.
Refinement tests a cell's enclosing ball against each field and compares
its longest edge with 1.45 times the target, allowing for diagonals.
Interfaces also get automatic refinement based on their bounding size.
Parallel workers classify cells and nodes. Topology changes and Python
distance functions run serially.

For an existing linear mesh, call ``space.refine(marked=mask)``. Transfer
piecewise constant data with ``values[child.parent_cells]`` or
``loads[child.parent_facets]``. Refinement preserves the existing faceted
geometry. For better geometry accuracy rebuild from the original sample.

Quality and limits
------------------

Mean-ratio quality is one for a regular simplex and approaches zero for
a degenerate one. Use ``guide.mesh(fit_interfaces=True, quality_passes=2)``
to repair a planar waveguide mesh. Each diagonal exchange uses two
triangles of the same material forming a convex quadrilateral. This
preserves the segmented boundary and material area. The default of zero
passes retains the original grid.

In 3D, optimization preserves prescribed wall planes and tries tetrahedral
two-to-three and three-to-two flips. It fixes exterior and labeled
interface nodes and checks the worst quality in each affected neighborhood.
Thin cuts and slivers can remain. Check the report before solving.

Run ``python validation/interface_quality.py`` to compare zero and two
passes at three resolutions on an offset disk and a capped cylinder.
The script reports the number of cells below 0.1, the minimum ratio,
area or volume error against the analytical shape, and elapsed seconds.
The cylinder uses Studio's native footprint path. It checks every cell
against both cap planes. In that path the mesher projects nearby vertices
radially before fitting and can split long chords on isolated walls.
Extra work and extra cells on coarse grids are possible. Check solution
convergence separately from the shape error.

Resolve thin features explicitly. A sign-change test can miss a solid
contained within one cell or multiple crossings of the same edge.
Boolean operations use signed distance combinations and create a
single replacement material. STL imports require consistent orientation,
matching edges and no self-intersections. The importer checks incidence, vertex rings
and triangle intersections before fitting. For complex CAD meshes,
``from_gmsh`` accepts a uniform mesh of either four-node or ten-node
tetrahedra. Physical volume tags carry the material names.

Sizing a narrow gap
-------------------

For two separated spheres, set ``feature_sizing(intervals=3)`` before
meshing. When the gap is smaller than the smaller radius and the largest
base step, the engine targets a spacing of one third of the gap near
the closest points and grades the spacing back toward the bulk. Check
the actual local edge lengths after fitting. This rule also works for
centres on a diagonal.

.. code-block:: python

    import OptiFEM as fem

    sample = fem.Sample(size=(3e-6, 2e-6, 2e-6))
    sample.add_sphere(name="left", center=(1.1e-6, 0.7e-6, 1e-6), radius=450e-9)
    sample.add_sphere(name="right", center=(1.82e-6, 1.24e-6, 1e-6), radius=350e-9)
    sample.feature_sizing(intervals=3, chord_error=8e-9)
    mesh = sample.mesh(resolution=350e-9, optimize=2)
    print(mesh.quality_report())

For thin planar films, target only the normal direction with
``set_spacing``. Use ``boundary_layers`` to grade intervals at a box face.
When exact layer spacing matters, leave smoothing off.


Quadratic tetrahedra
--------------------

Use ``order=2`` with :func:`OptiFEM.box_mesh` or :meth:`OptiFEM.Sample.mesh`.
To enrich a mesh you already have, including a linear Gmsh import, use
``quadratic = linear.quadratic()``. Labels, cell order, boundary facet order
and the original vertex indices are preserved. Reassemble operators on
the enriched mesh because the field has more degrees of freedom.

Each tetrahedron has four vertices followed by six shared edge midpoints
in local order 01, 12, 20, 03, 13, 23. Exterior triangles have three
vertices followed by the midpoints of 01, 12, 20. The straight enrichment uses quadratic
polynomials on affine tetrahedra. Curved interfaces retain the mesh's
piecewise planar approximation. For a sphere, refine the geometry before
raising the field order.

To fit curved mid-edge nodes at internal interfaces, install the optional
**cad** extra. The following model embeds a sphere in a cube. The host
and inclusion share the same nodes along their interface.

.. code-block:: python

    import numpy as np
    import OptiFEM as fem

    with fem.CAD(unit=1e-6) as cad:
        host = cad.occ.addBox(-1, -1, -1, 2, 2, 2)
        bead = cad.occ.addSphere(0.12, 0, 0, 0.55)
        mesh = cad.mesh(regions={"host": [host], "bead": [bead]},
                        spacing=0.3, curvature=8, order=2)
    inside = mesh.cell_labels == list(mesh.region_names).index("bead")
    volume = mesh.measures[inside].sum()
    print("Relative volume error", abs(volume / (4*np.pi*(550e-9)**3/3) - 1))

The default optimizer adjusts high-order nodes before integration.
The engine rejects folded elements detected at quadrature points.
Refine the base mesh if this happens. Thermal conduction, electrostatics
and DC conduction accept the enriched space. The vector edge-element
solver requires a linear geometry. Studio's interactive tetrahedral
preview also uses linear geometry.

In barycentric coordinates the vertex functions are
:math:`L_i(2L_i-1)` and the edge functions are :math:`4L_iL_j`.
Constant source densities still take one value per cell or exterior face.
For a cell of volume :math:`V` the integrated basis weights are
:math:`-V/20` at each vertex and :math:`V/5` at each midpoint.
On a face of area :math:`A` they are zero at each vertex and
:math:`A/3` at each midpoint.

Here P2 means second-degree spatial interpolation. MomentRT uses
the same symbol for an angular expansion of radiance. Changing the
element order leaves the optical diffusion equation unchanged.

See :doc:`gallery/extra/quadratic_tetrahedra` for a comparison at equal node count.

Resolving gaps and walls
------------------------

.. code-block:: python

   from OptiFEM import Sample

   sample = Sample(size=(1, 1, 1))
   sample.add_box(name="left", origin=(0, 0, 0), size=(0.49, 1, 1))
   sample.add_box(name="right", origin=(0.51, 0, 0), size=(0.49, 1, 1))
   sample.feature_sizing(intervals=3, chord_error=0.001)
   sample.boundary_layers(face="z_max", first=0.01, count=3, growth=2)
   mesh = sample.mesh(resolution=0.25)

The 0.02 m gap receives three intervals along x. The wall contributes
planes at depths 0.01, 0.03 and 0.07 m. Other cuts can subdivide them.
Plane spacing affects the whole cross section. For spheres, chord error
in metres sets a curvature-dependent size target before fitting.
Use mesh optimization separately to improve unconstrained vertices and
inspect element quality after fitting.

Curved scalar elements
----------------------

On a linear tetrahedral mesh, ``mesh.curved_boundary(project=project)``
returns a quadratic space. The callback receives exterior edge midpoints
as an array of shape (edges, 3) in metres and returns their projected
positions. Leave midpoints on planar faces unchanged. Volume and surface
integration use the mapped basis. A failed Jacobian check at a quadrature
point rejects the projection. Check convergence under refinement because
sampled checks cannot exclude every fold. This mapping applies to scalar
elements and does not curve Maxwell edge elements.

Automatic electrode clearances
-------------------------------

With Gmsh installed, run the following example to mesh an oxide block
containing two electrodes. The CAD backend detects a 200 nm gap between
distinct nonintersecting regions. The requested three intervals set a
surface spacing target of about 67 nm on both electrodes. Inspect the
resulting mesh and check convergence of your observable separately.

.. literalinclude:: ../../examples/clearance_mesh.py
   :language: python

The minimum quality threshold applies to linear tetrahedra. If the
threshold fails and optimization is enabled, one Netgen optimization
pass runs before a final check. Small clearances can be expensive since
the sizing applies to the whole region surface. Self-clearances inside a
single solid and contacts are excluded.

For a Scientific-Mesh snapshot, pass ``check_topology=True`` to
``from_tetrahedra`` to reject duplicate cells, nonmanifold faces,
overlapping neighbors and inconsistent shared quadratic nodes. This
uses an additional face table and does not check distant intersections.

Thin coating with a resolved thermal interface
-------------------------------------------------

This example uses a 10 µm film over a 90 µm substrate. Both layers
have equal thermal resistance per unit area. The exact interface
temperature is 310 K and the heat flux is 1 MW/m² along positive z.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   section = fem.rectangle_mesh(size=(1e-3, 2e-3), shape=(5, 6))
   labels = np.tile([0, 1, 1], (len(section.cells), 1)).T
   stack = fem.TetrahedralMesh.extrude(
       points=section.points,
       triangles=section.cells,
       heights=[0, 1e-5, 5e-5, 1e-4],
       labels=labels,
       names=("film", "base"),
   )
   refined, parents, endpoints = stack.refine(
       marked=np.flatnonzero(stack.labels == 0),
       lengths=[200e-6, 200e-6, 2e-6],
   )
   mesh = fem.from_tetrahedra(mesh=refined, check_topology=True)
   solver = fem.ThermalSolver(mesh=mesh, conductivity={"film": 1.0, "base": 9.0})
   solver.set_temperature(boundary="z_min", temperature=320)
   solver.set_temperature(boundary="z_max", temperature=300)
   state = solver.solve()
   print("Mean axial heat flux (W/m²)", state.flux[:, 2].mean())

Each marked tetrahedron requests one split along its longest edge
in the scaled coordinate system. The lengths bias the direction of
one pass. They do not enforce a final spacing. Splits propagate
around incident edges to preserve shared faces. Inspect quality
when layer thickness is small compared with the planar spacing.


Editing a STEP assembly
-----------------------

With the optional CAD extra, run ``python examples/edit_assembly.py``.
The same saved electrode selections and two conductivities give 0.667 mA
and 0.500 mA as the first lead grows from 1 to 1.5 mm. The independent
reference is the sum of the two series resistances.

``CAD.contact_areas`` measures shared faces on temporary fragments in
squared model units. Check for volumetric interference separately.
``CAD.assembly_mesh`` requires a stable part name per solid and unique
exposed planar terminals on signed Cartesian supports. Record signatures
before editing. Supply the same names after reimport. A missing, split or
partly buried terminal should trigger a review. Mesh fragmentation bonds
interfaces perfectly. It does not impose a contact resistance.

``examples/bracket_assembly.py`` uses the optional Gmsh sample
``as1-tu-203.stp``. It uses ``CAD.import_assembly`` to match STEP product paths, extends the
base plate and reuses the saved terminals. Its illustrative conductivities
are chosen to test the workflow.

Use ``CAD.simplify`` with a diameter threshold, protected face tags and
a volume budget before meshing. Inspect the result, since a small feature
can control flow or current. For local edits to existing linear meshes,
``TetrahedralMesh.remesh_edit`` moves selected vertices and refines incident
tetrahedra. Check for remote collisions separately. On quadratic meshes,
``jacobian_bounds`` bounds the determinant over the entire reference
tetrahedron. A nonpositive lower bound is inconclusive. Use
``from_tetrahedra(mesh=grid, check_topology=True)`` to require a positive
bound before importing quadratic cells. ``repair_curvature``
can move shared edge nodes toward their chords within a displacement
budget in metres. Check CAD deviation after repair.

Graded cross-sections
---------------------

For a waveguide with separated elliptical inclusions, call
``guide.mesh(resolution=64, unstructured=True, mesh_wavelength=1.55e-6)``.
The wavelength is in metres. The mesher samples each closed interface,
protects its segments and adds interior points with graded spacing.
Optical sizing targets eight intervals per material wavelength and three
per skin depth. These are sizing targets. Compare effective indices at
successive resolutions to establish accuracy. Unsupported layouts use
the fitted grid path.

Directional refinement
----------------------

For scalar fields, ``OptiFEM.refinement.flux_metric`` builds a metric
from jumps in normal flux between neighbours. Use the resulting tensors
with the tetrahedral mesh's ``refine`` method to favour edges aligned
with the strongest jump. Neighbours sharing a split edge are refined
together. The indicator measures local disagreement and does not
provide a bound on solution error.

Run ``python validation/mesh_physics.py`` from the repository root to
record errors, mesh sizes and timings for three resolutions of ten
analytical cases. Several scalar cases share the same differential
operator. The studies do not validate arbitrary coupled models.
