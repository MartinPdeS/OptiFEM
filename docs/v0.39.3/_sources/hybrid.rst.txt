Mapped and swept scalar meshes
==============================

Use these meshes for steady isotropic conduction with prescribed end
values and insulated sides. Supply SI coordinates. In 2D the two ends
are the first and last x lines or radial boundaries. Currents are per
unit depth. In 3D the ends are the bottom and top z planes.

.. code-block:: python

   import numpy as np
   from OptiFEM.hybrid import mapped_mesh, solve_diffusion, wall_axis

   ring = mapped_mesh(x=np.linspace(1., 2., 17), y=None, sectors=64)
   voltage = solve_diffusion(mesh=ring)
   print(voltage.residual[ring.end].sum(), 2*np.pi / np.log(2))

   z = wall_axis(length=1e-3, first=1e-5, layers=3, growth=1.5, interior=6)
   line = np.linspace(0, 1e-3, 9)
   mesh = mapped_mesh(x=line, y=line, z=z, transition=5)
   k = np.concatenate([np.where(b.intervals < 6, 10., 2.) for b in mesh.blocks])
   heat = solve_diffusion(mesh=mesh, conductivity=k, source=1e8,
                          start=300., end=300.)
   print(heat.values.max(), -heat.residual[mesh.start].sum(),
         -heat.residual[mesh.end].sum())

Each wall gets the requested number of geometrically growing layers.
Overlapping stacks fail before meshing. The interior intervals are uniform.
Rings use straight chords and share the seam. Refine both angular and
radial counts when estimating conductance error.

With z and no transition the cells are hexahedra. In the zero-based
transition interval each column uses five pyramids and two tetrahedra.
Each following interval contains two triangular prisms per column.
The default budget is 500,000 cells. Per-cell inputs follow block order.
Use ``assemble_diffusion`` for the sparse stiffness, integrated source
and individual cell areas or volumes.

Assembly runs on the CPU with linear tetrahedra, bilinear quads, trilinear
hexes, triangular wedges and collapsed-coordinate pyramids. The solver
uses Jacobi-preconditioned conjugate gradients. The backend argument is
forwarded to the constrained solver. Only CPU double precision was tested
in this study. Use generated meshes unchanged. Jacobians are checked at
integration points, which cannot certify arbitrary imported cells.
These spaces cover scalar diffusion only. Vector wave elements and
general CAD sweeps require separate implementations.
