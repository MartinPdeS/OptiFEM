Scalar fiber modes
==================

The transverse problem is
:math:`(M_{n^2} - K/k_0^2) u = n_\mathrm{eff}^2 M u`.
Here :math:`K` is the stiffness matrix, :math:`M` is the consistent mass
matrix and :math:`k_0=2\pi/\lambda`. The cladding ends at a zero-field
boundary. Check convergence with both outer radius and mesh resolution.
For a step-index fiber, modes below the cladding index are box modes.
This scalar approximation cannot distinguish vector polarizations.

Set ``order=2`` to put extra nodes on the core and outer circles. The
quadratic map interpolates these nodes and the field with the same basis.
A tensor product of four-point Gauss rules mapped to a triangle integrates
the mass exactly and approximates the curved stiffness integrals.
Use ``space.quadratic()`` on a custom linear triangulation to share edge nodes.
The original cell order is preserved for material arrays.

.. literalinclude:: ../../examples/fiber.py
   :language: python


Interpret the arrays
--------------------

``solve_modes`` returns effective indices in descending order and one
field per **column** of shape ``(nodes, modes)``. The columns are orthonormal
in the consistent mass matrix. A sign reversal leaves the mode unchanged.
Compare subspaces when two eigenvalues nearly coincide.

Use :meth:`OptiFEM.FunctionSpace.sample_grid` to evaluate a field on a
regular grid. Row indices follow y and columns follow x. Values outside
the triangulation are NaN. Squaring a peak-normalized field gives relative
intensity, with no absolute power calibration.

See :doc:`gallery/2D/fiber_mode` and :doc:`gallery/2D/mode_convergence`.

The mode solver uses real refractive indices and a symmetric eigenproblem.
The ``workers`` argument controls assembly of the interior matrices.
Complex sparse operators are available separately for driven systems.
