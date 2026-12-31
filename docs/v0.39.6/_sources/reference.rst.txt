API
===

.. contents:: Public interface
   :local:
   :depth: 1

Geometry and mesh data
----------------------

.. autoclass:: OptiFEM.Sample
   :members:

.. autofunction:: OptiFEM.rectangle_mesh

.. autoclass:: OptiFEM.Octree
   :members:

.. autofunction:: OptiFEM.delaunay_mesh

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

Three-dimensional electromagnetic scattering
---------------------------------------------

.. autofunction:: OptiFEM.solve_scattering_3d

.. autoclass:: OptiFEM.FreeSpaceResult

.. autofunction:: OptiFEM.solve_maxwell_3d

.. autofunction:: OptiFEM.solve_tem_network

.. autoclass:: OptiFEM.TEMNetwork
   :members:

.. autofunction:: OptiFEM.verify_network

.. autofunction:: OptiFEM.refinement_estimate

.. autofunction:: OptiFEM.sweep_maxwell_3d

.. autoclass:: OptiFEM.Scattering3D

Waveguide modes
---------------

.. autoclass:: OptiFEM.Material
   :members:
   :special-members: __call__

.. autoclass:: OptiFEM.Waveguide
   :members:

.. autoclass:: OptiFEM.WaveguideMesh
   :members:

.. autoclass:: OptiFEM.MaxwellSolver
   :members:

.. autoclass:: OptiFEM.ConvergenceStudy
   :members:

.. autofunction:: OptiFEM.track_modes

.. autofunction:: OptiFEM.verify_modes

.. autoclass:: OptiFEM.VerificationCheck
   :members:

.. autoclass:: OptiFEM.VerificationResult
   :members:

.. autofunction:: OptiFEM.parameter_sweep

.. autofunction:: OptiFEM.solve_modes

.. autofunction:: OptiFEM.solve_mode_adaptive

.. autofunction:: OptiFEM.solve_vector_modes

.. autofunction:: OptiFEM.sweep_vector_modes

.. autofunction:: OptiFEM.group_index

.. autofunction:: OptiFEM.dispersion

.. autofunction:: OptiFEM.chromatic_dispersion

.. autofunction:: OptiFEM.dispersion_slope

.. autoclass:: OptiFEM.VectorModes
   :members:

Results and operators
---------------------

.. autoclass:: OptiFEM.AdaptiveResult

.. autoclass:: OptiFEM.SparseMatrix
   :members:

.. autoclass:: OptiFEM.SparseLU
   :members:

.. autoclass:: OptiFEM.LinearSolver
   :members:

.. autoclass:: OptiFEM.AssemblyPlan
   :members:

.. autoclass:: OptiFEM.ElementOperator
   :members:

.. autoclass:: OptiFEM.AffineElements
   :members:

.. autoclass:: OptiFEM.MixedSpace
   :members:

.. autoclass:: OptiFEM.ConstrainedSystem
   :members:

.. autoclass:: OptiFEM.LinearResult
   :members:

Interactive figures
-------------------

Install the documentation extra to reproduce the gallery views. Use
``figure.show()`` to open a returned Plotly figure in a Python script.

.. autofunction:: OptiFEM.plotting.grid_figure

.. autofunction:: OptiFEM.plotting.mesh_figure

.. autofunction:: OptiFEM.plotting.mode_figure

Optical templates
-----------------

.. autoclass:: OptiFEM.geometries.StepIndexFiber

.. autoclass:: OptiFEM.geometries.GradedIndexFiber

.. autoclass:: OptiFEM.geometries.RingCoreFiber

.. autoclass:: OptiFEM.geometries.MulticoreFiber

.. autoclass:: OptiFEM.geometries.PhotonicCrystalFiber

.. autoclass:: OptiFEM.geometries.HollowCoreFiber

.. autoclass:: OptiFEM.geometries.AntiresonantFiber

.. autoclass:: OptiFEM.geometries.PANDAFiber

.. autoclass:: OptiFEM.geometries.BowTieFiber

.. autoclass:: OptiFEM.geometries.DShapedFiber

.. autoclass:: OptiFEM.geometries.StripWaveguide

.. autoclass:: OptiFEM.geometries.RibWaveguide

.. autoclass:: OptiFEM.geometries.DirectionalCoupler

.. autoclass:: OptiFEM.geometries.SlotWaveguide

.. autoclass:: OptiFEM.geometries.MultilayerWaveguide

.. autoclass:: OptiFEM.geometries.HybridPlasmonicWaveguide

.. autoclass:: OptiFEM.geometries.SuspendedWaveguide

.. autoclass:: OptiFEM.geometries.SubwavelengthArray

Optical design
--------------

.. autoclass:: OptiFEM.AnisotropicMaterial
   :members:
   :special-members: __call__

.. autofunction:: OptiFEM.sensitivity

.. autoclass:: OptiFEM.SensitivityResult

.. autofunction:: OptiFEM.optimize_pml

.. autoclass:: OptiFEM.PMLResult

Symmetry and propagation
------------------------

.. autoclass:: OptiFEM.Rotation
   :members:

.. autofunction:: OptiFEM.sector_mesh

.. autofunction:: OptiFEM.eigenmode_expansion

.. autoclass:: OptiFEM.EMEPlan
   :members:

.. autofunction:: OptiFEM.adaptive_expansion

.. autofunction:: OptiFEM.nested_fiber_mesh

.. autofunction:: OptiFEM.qualify_nested_fiber

.. autoclass:: OptiFEM.EMEResult
   :members:

Steady multiphysics
--------------------

.. autoclass:: OptiFEM.MultiphysicsMaterial

.. autoclass:: OptiFEM.ThermalProperties

.. autoclass:: OptiFEM.ElectricalProperties

.. autoclass:: OptiFEM.multiphysics.SteadySolver
   :members:

.. autoclass:: OptiFEM.ThermalSolver
   :members:

.. autoclass:: OptiFEM.CurrentSolver
   :members:

.. autoclass:: OptiFEM.ElectrostaticSolver
   :members:

.. autoclass:: OptiFEM.StaticField
   :members:

Coupled systems and photonics
-----------------------------

.. autoclass:: OptiFEM.CoupledSystem
   :members:

.. autoclass:: OptiFEM.CoupledState

.. autoclass:: OptiFEM.FieldTransfer
   :members:

.. autofunction:: OptiFEM.solve_photothermal

.. autoclass:: OptiFEM.PhotothermalResult

.. autoclass:: OptiFEM.PlanarMaxwell
   :members:

.. autoclass:: OptiFEM.GuidedPorts

.. autoclass:: OptiFEM.Resonances

.. autofunction:: OptiFEM.connect_ports

.. autofunction:: OptiFEM.drude_lorentz

.. autofunction:: OptiFEM.polarization_far_field
