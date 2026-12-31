Modeling guide
==============

Start with :doc:`getting_started` for installation and a first solve.
Supply coordinates, radii and wavelengths in meters. Preserve the mesh
ordering when attaching values to points or cells.

.. toctree::
   :caption: Foundations
   :maxdepth: 1

   getting_started
   meshes
   mesh_checks
   cad_import
   cad_repair
   cad_integration
   cad_bounds
   curved_blocks
   cad_verification
   cad_conduction
   cad_selections
   hybrid
   hybrid_quadratic
   metric_blocks
   prism_layers
   spatial_metric
   optical_sizing
   fitted_spheres
   fitted_fiber
   adaptive_fiber
   ring_adaptation
   layer_mesh
   thermal_refinement
   probe_refinement
   adaptive_thermal
   predicates
   resolution
   adaptation
   weak_forms
   systems
   evolution

.. toctree::
   :caption: Photonics
   :maxdepth: 1

   modes
   vector
   waveguides
   sectors
   eme
   maxwell_3d
   periodic_cells
   optical_design
   coupled_photonics

.. toctree::
   :caption: Transport and coupled devices
   :maxdepth: 1

   diffusion
   multiphysics
   device_design
   design

.. toctree::
   :caption: Accuracy and performance
   :maxdepth: 1

   observables
   verification
   scalability
