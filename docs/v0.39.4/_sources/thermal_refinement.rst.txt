From a waveguide section to a steady heat solve
===============================================

For a straight, untapered device, sweep a conforming linear section
through a sequence of axial planes in metres. Holes, material interfaces
and exterior edges extend the full length. The smaller vertex number
on each section edge connects diagonally to the larger number on the
next plane. This gives matching triangles on both sides of each wall.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem
   from OptiFEM.layer_mesh import layer_mesh
   from OptiFEM.swept_mesh import sweep_section
   from OptiFEM.thermal_refinement import refine_thermal
   from OptiFEM.constrained_quality import optimize_constrained

   guide = fem.Waveguide(size=(4e-6, 6e-6), background=1.44)
   guide.add_rectangle(name="core", width=4e-6, height=0.4e-6, material=3.45)
   section = layer_mesh(guide=guide, shape=(20, 30))
   index = section.refractive_index(wavelength=1.55e-6)
   effective, modes = fem.solve_modes(
       space=section.space, wavelength=1.55e-6, refractive_index=index.real
   )
   u = modes[section.space.cells, 0]
   intensity = (np.sum(u**2, axis=1) + np.sum(u, axis=1)**2) / 12
   sweep = sweep_section(section=section.space, planes=np.linspace(0, 2e-6, 6))
   mesh = sweep.space
   heat = intensity[sweep.triangles] * (mesh.cell_labels == 1)
   heat *= 1e-3 / (heat @ mesh.measures)
   k = np.where(mesh.cell_labels == 1, 100., 1.4)
   rhs = np.bincount(mesh.cells.ravel(), weights=np.repeat(heat * mesh.measures / 4, 4))
   wall = np.unique(mesh.boundary_facets)
   matrix = mesh.stiffness(coefficient=k)
   system = fem.ConstrainedSystem(matrix=matrix, dofs=wall, values=np.zeros(len(wall)))
   t = system.solve(rhs=rhs).values
   print("Heat removed (W)", (rhs - matrix @ t)[wall].sum())
   step = refine_thermal(mesh=mesh, temperature=t, conductivity=k, source=heat,
                         fraction=0.55, max_cells=30000)
   if len(step.marked):
       child_heat = heat[step.space.parent_cells]
       print(len(child_heat), step.budget_limited)

The exact triangle mean of the squared scalar field sets the relative
source strengths in the core. The calculation prescribes 1 mW absorbed
uniformly along the propagation direction. All walls have zero temperature
rise. The summed boundary reaction checks energy balance. It cannot
establish temperature accuracy or predict optical loss. Repeat the solve
after refinement with inherited sources and the new boundary indices.
Use sweep.intervals to apply a separate axial profile. For untrusted
sections, enable intersections=True to check for remote intersections.

Choosing cells
--------------

For fixed wall temperatures and piecewise constant isotropic conductivity,
the squared score includes cell volume times squared diameter times
mean squared heat source divided by conductivity. On each interior facet
add half its measure times its diameter times the squared jump in normal
heat flux divided by the greater adjacent conductivity to each neighbor.
This indicator guides refinement. It gives no guaranteed error bound.
It omits surface loads, contact resistance and natural wall residuals.

The largest scores are marked until their sum reaches the requested
fraction. Conforming longest-edge splits can affect unmarked neighbors.
A reduced marked set may be returned when the cell budget binds. An empty
set leaves the mesh unchanged. Inspect budget_limited before stopping.
The C++ planner counts all children before creating the refined space.
A split adds one child per incident element. In a tetrahedron the edge
opposite the first cut survives in both daughters, so splitting that
edge adds one extra child. The planner uses the same length and node
ordering as the native splitter. It counts one new node per distinct
marked edge. This avoids repeatedly constructing and rejecting meshes
when the limit binds. Counts do not bound peak memory in bytes.

For automatic stopping, heat balance and a node cap, see
:doc:`adaptive_thermal`.

Optimization and transfer
-------------------------

Use optimize_constrained(mesh=mesh, max_cells=30000) when all inputs can
be reconstructed on the new cells. Smoothing and flips can invalidate
cell data, parents and interior selections. Recompute the source on the
new geometry. Preserve the unoptimized mesh when relying on parent maps.
Each accepted pass retains wall and material facet identities and positions,
checks measure and winding and avoids worsening the minimum, first
percentile and count below 0.1. Exact remote intersection checks are
optional. Graded meshes can intentionally contain slender elements.
Check the physical solution before adopting the optimized result.
