Anisotropic block sweeps
========================

Use ``metric_blocks`` to sweep axis-aligned material blocks with shared
vertices, graded layer heights and a directional spacing target.
The result is a :doc:`native hexahedral mesh <hybrid>`. All supplied
planes remain in the grid. A single tensor lattice connects the blocks,
including at corners. A narrow feature therefore propagates refinement
across the corresponding coordinate strip.

.. code-block:: python

   import numpy as np
   from OptiFEM.metric_blocks import metric_blocks
   from OptiFEM.hybrid import solve_diffusion

   fit = metric_blocks(
       x=[0, 1], y=[0, 1], z=[0, 0.49, 0.51, 1],
       metric=np.diag([16, 4, 36]),
       layers={
           ("z", 0, 1): (0.02, 3, 1.3),
           ("z", 3, -1): (0.02, 3, 1.3),
       },
       gap_intervals=2, max_growth=1.5, max_cells=10000,
   )
   conductivity = np.repeat([1.0, 0.1, 2.0], [len(b.cells) for b in fit.mesh.blocks])
   result = solve_diffusion(mesh=fit.mesh, conductivity=conductivity)
   print(fit.mesh.cell_count, fit.max_growth, fit.max_metric_length)

Coordinates are in metres. A wall key specifies axis, zero-based
input plane index and direction (+1 or -1) into a neighboring span.
Its value gives the first thickness in metres, number of rows and
geometric growth factor. Each setting covers the entire selected
plane. Internal planes may have independent layers on either side.
Reserve space for at least one free interval between opposing stacks.
The algorithm rejects colliding stacks, unresolvable spacings and
incompatible growth or metric constraints. Reduce the thickness,
growth or row count if there is insufficient transition space.

Metric interpretation and checks
--------------------------------

Supply a real symmetric positive definite 3 by 3 tensor in inverse
square metres, globally or per block with shape
``(nz, ny, nx, 3, 3)``. The number of blocks on each axis is one less
than its input plane count. The returned mesh stores one connectivity
block per material box in this order, with x varying fastest.

A diagonal entry :math:`1/h_i^2` sets maximum spacing :math:`h_i`.
For a rotated tensor :math:`M`, let :math:`D` be the diagonal matrix
of inverse square roots of its diagonal entries. The planner reduces
each spacing by the square root of the largest eigenvalue of
:math:`D M D`. Cells remain axis aligned. Adjacent spans share the
most restrictive transverse targets. For each free span the widest
allowed rows are limited by growth from both ends and by the metric.
A search finds enough such rows to cover the span and normalizes their
sum. Coarser neighbors are then tightened until the growth check passes.

Each projected gap receives at least ``gap_intervals`` intervals.
``max_metric_length`` is the maximum square root of the largest
eigenvalue of :math:`H M H` for diagonal cell widths :math:`H`.
It must be at most one up to roundoff. ``max_growth`` reports the
largest neighboring width ratio in either direction. The Cartesian
Jacobian is constant throughout each cell. Its minimum in cubic metres
is the smallest product of the three interval widths. The mesh checks
a scale-dependent determinant margin before creating 3D connectivity.
The cell budget includes conformity across all strips.

Adapting to a scalar solution
-----------------------------

.. code-block:: python

   from OptiFEM.metric_blocks import recovered_metric

   settings = dict(x=[0, 1], y=[0, 1], z=[0, 0.5, 1])
   first = metric_blocks(**settings, metric=np.diag([4, 4, 16]))
   field = solve_diffusion(mesh=first.mesh, source=2, end=0)
   metric = recovered_metric(blocks=first, values=field.values, atol=0.002)
   second = metric_blocks(**settings, metric=metric)
   refined = solve_diffusion(mesh=second.mesh, source=2, end=0)

For each block, second divided differences of the vertex values estimate
the maximum axial curvature. A linear interpolation error estimate of
:math:`h_i^2 |u_{ii}|/8` receives one third of the requested absolute
field tolerance per axis. The recovered diagonal entries can only
increase, preserving the previous metric as a lower bound. Use at
least two intervals per direction in each block. Repeat the original
wall and material settings when rebuilding. Reassemble and solve on the
new mesh. The estimate assumes smooth variation inside a block and can
miss unresolved peaks. Check the physical quantity independently.

For the example above the exact temperature rise is :math:`z(1-z)`
in K with unit conductivity and 2 W/m³ heating. Refinement changed
the grid from 2 by 2 by 4 to 2 by 2 by 20. The maximum cell-center
error fell from 0.015625 K to 0.000625 K, with 16 and 80 cells.
Run ``python -m pytest tests/test_metric_blocks.py`` for the
adaptation case, rotated metric checks and thin-layer resistance tests
at metre, micrometre and nanometre scales.

From STEP to labelled hexahedra
--------------------------------

Use ``sweep_boxes`` for axis-aligned rectangular parts. It checks the
edge types, faces, corners and volume of each solid, collects the material
planes and verifies each direct face contact before building the grid.
Every declared part has one distinct name. Coordinates must agree exactly
at shared corners. Ambiguous or rotated boxes require a different mesh.

.. code-block:: python

   from OptiFEM.cad_import import checked_import
   from OptiFEM.cad_blocks import sweep_boxes
   from OptiFEM.hybrid import solve_diffusion
   import numpy as np

   with checked_import(path="film.step") as model:
       lower, upper = model.tags
       stack = sweep_boxes(
           cad=model.cad, parts={"lower": lower, "upper": upper},
           metric=np.eye(3)*4e6, gap_intervals=3, fill="film",
       )
   k = stack.cell_values({"lower": 10, "upper": 10, "film": 0.01})
   state = solve_diffusion(mesh=stack.fit.mesh, conductivity=k)
   print(stack.volumes_m3, stack.contacts_m2)

The example assumes two 1 mm cubes separated by a 1 µm film along Z.
Unassigned space is rejected by default. Specifying ``fill`` assigns that
material to **all** uncovered blocks inside the bounding box, including
exterior space around a step. It joins them to all adjoining faces.
Check the returned volumes and contact areas before solving. Omit
``fill`` for a rectangular stack without voids and list each intentional
face bond in ``contacts``. Layers and metrics use the sorted unique
coordinate planes of the entire assembly. Inspect the part order when
reading STEP files.
