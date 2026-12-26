Getting started
===============

Choose a version
----------------

For the published package, run ``python -m pip install OptiFEM``.
The vector, octree and extended solver examples require OptiFEM
0.4.0 or later. To upgrade, run ``python -m pip install --upgrade OptiFEM``.

Install from a checkout
-----------------------

Use CPython 3.12, 3.13 or 3.14 and a C++17 compiler. From the directory
containing ``pyproject.toml``, run

.. code-block:: console

   python -m pip install -e .
   python -c "import OptiFEM as fem; print(fem.__version__, fem.__file__)"

NumPy is the only required Python runtime dependency. The build unpacks
Eigen and Spectra from the source distribution. For the plots in the
:doc:`gallery <gallery/index>`, install the documentation extra with
``python -m pip install -e ".[documentation]"``. For a standalone C++
build, see :doc:`native`.

Compute a first mode
--------------------

This step-index fiber has a core radius of 4.1 µm and numerical aperture
0.14. A finite cladding extends to eight core radii.

.. literalinclude:: ../../examples/fiber.py
   :language: python

Expect an effective index near **1.44749**. It lies between the core and
cladding indices. The propagation constant is about
:math:`5.868 \times 10^6\,\mathrm{m}^{-1}`. Plot the
:doc:`mode intensity <gallery/2D/fiber_mode>` or see :doc:`modes` for the
eigenproblem and normalization.

Check a diffusion calculation
-----------------------------

.. code-block:: console

   python examples/slab.py

This prints the mean nodal fluence rate at each end and the integrated
balance residual in watts. The residual should be near zero. Compare
the depth profile with the :doc:`analytical slab <gallery/1D/slab_balance>`
to check the discretization error as well.

Troubleshooting
---------------

* **Cannot import the native extension.** Run the install command again
  after C++ changes. Check the printed module path outside the checkout.
* **Invalid or degenerate cell.** Check that each simplex has distinct,
  non-collinear vertices in 2D or non-coplanar vertices in 3D. Inspect
  interfaces with very small features.
* **Singular diffusion system.** Each disconnected component needs positive
  absorption or a boundary that leaks light.


Find solvers by domain
----------------------

Domain modules expose the same objects as the top-level API. A coupled
model can import each stage from its own domain.

.. code-block:: python

   from OptiFEM.electromagnetics import solve_scattering_3d
   from OptiFEM.electrostatics import CurrentSolver, ElectrostaticSolver
   from OptiFEM.fluidics import laminar_flow, trace_particles
   from OptiFEM.photonics import Waveguide, MaxwellSolver
   from OptiFEM.thermal import ThermalSolver
