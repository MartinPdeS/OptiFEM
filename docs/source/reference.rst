API
===

.. contents:: Public interface
   :local:
   :depth: 1

Geometry and mesh data
----------------------

.. autoclass:: OptiFEM.Sample
   :members:

.. autofunction:: OptiFEM.box_mesh

.. autofunction:: OptiFEM.fiber_mesh

.. autofunction:: OptiFEM.from_gmsh

.. autoclass:: OptiFEM.FunctionSpace
   :members:

Diffusion
---------

.. autofunction:: OptiFEM.solve_diffusion

.. autoclass:: OptiFEM.DiffusionSolver
   :members:

Waveguide modes
---------------

.. autofunction:: OptiFEM.solve_modes

.. autofunction:: OptiFEM.solve_mode_adaptive

Results and operators
---------------------

.. autoclass:: OptiFEM.AdaptiveResult

.. autoclass:: OptiFEM.SparseMatrix
   :members:

.. autoclass:: OptiFEM.SparseLU
   :members:

Interactive figures
-------------------

Install the documentation extra to reproduce the gallery views. Use
``figure.show()`` to open a returned Plotly figure in a Python script.

.. autofunction:: OptiFEM.plotting.mesh_figure

.. autofunction:: OptiFEM.plotting.mode_figure
