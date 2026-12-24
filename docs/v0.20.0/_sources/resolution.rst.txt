Where to refine a mesh
======================

Choose a geometric length scale before tuning solver tolerances. An
unresolved film can disappear from a calculation even when the linear
system is solved accurately.

Thin layers
-----------

A 100 µm film needs several elements in depth. Applying the same small
spacing across a 4 mm width would add many lateral nodes.

.. code-block:: python

   import numpy as np
   import OptiFEM as fem

   sample = fem.Sample(size=(4e-3, 4e-3, 2e-3))
   sample.add_layer(name="film", thickness=100e-6,
                    resolution=(0.5e-3, 0.5e-3, 20e-6))
   sample.add_layer(name="bulk", thickness=1.9e-3)
   mesh = sample.mesh(resolution=(0.5e-3, 0.5e-3, 0.25e-3))
   print(np.unique(mesh.points[:, 2]) * 1e6)  # depths in µm
   print(mesh.quality_report())

Depth spacing applies inside the film. Lateral grid planes span the
domain. Use ``sample.set_spacing`` for an existing layer or box.
Inspect the worst cells when using large aspect ratios. For a sphere,
use :doc:`local interface refinement <meshes>` instead.

Small illuminated regions
-------------------------

An :doc:`octree <gallery/3D/octree_corner>` splits selected leaves into
eight children. Mark leaves in the current ``tree.centers`` order and
recompute the mask after every change. Coarsening merges complete
marked sibling sets. Generate a fresh tetrahedral mesh with ``tree.mesh()``
and reassign materials after changing the tree.

Check total volume, exterior area and cell quality. Abrupt depth changes
can make narrow transition tetrahedra. Mark a wider neighborhood to
smooth the change of scale. The optional ``delaunay_mesh`` function
requires SciPy and fills a point cloud's convex hull. It cannot preserve
holes or enforce internal material surfaces.

A detector on the boundary
--------------------------

When only part of the output face is measured, use a second solve to
identify where the detector is sensitive to errors.

.. code-block:: python

   centers = mesh.points[mesh.boundary_facets].mean(axis=1)
   top = np.isclose(centers[:, 2], 0, atol=1e-12)
   bottom = np.isclose(centers[:, 2], 2e-3, atol=1e-12)
   radius = np.linalg.norm(centers[:, :2] - 2e-3, axis=1)
   detector = (bottom & (radius < 0.8e-3)).astype(float)
   solver = fem.DiffusionSolver(space=mesh, diffusion=3e-4, absorption=20, leakage=0.5)
   result = solver.solve_adaptive(boundary_source=top.astype(float),
                                  detector_weight=detector, max_iterations=2)
   print(len(mesh.cells), len(result.space.cells))

The product of illumination and detector residual magnitudes ranks the
cells. The stopping estimate still describes the illumination field.
Check detector convergence by measuring the same physical aperture
after refinement. See :doc:`adaptation` for coefficient transfer.

Curved interfaces
-----------------

For a sphere with radius R and desired circular sagitta e, use
``sample.add_sphere(name="bead", center=(2e-3, 2e-3, 1e-3), radius=0.4e-3, chord_error=5e-6)``
before generating the mesh. The spacing target is twice the square root
of e times (2R − e). Check the actual volume and area on a finer mesh.
Tetrahedral surfaces remain piecewise planar even with quadratic fields.
