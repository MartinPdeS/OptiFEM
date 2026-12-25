Studio coverage by symbol
-------------------------

Studio and its device laboratory directly reference 48 of 135 public engine exports.
This inventory tracks imports and module attributes. A reference can be
an internal implementation detail. An empty entry can still be reached
indirectly through another solver. Result types and low-level building
blocks are included. These counts do not measure feature parity.

Regenerate from paired checkouts with ``python tools/studio_coverage.py``.

.. list-table::
   :header-rows: 1

   * - Public symbol
     - Direct references
   * - ``__version__``
     - ``batch.py``, ``builder.py``, ``refinement.py``, ``server.py``
   * - ``acoustic_pressure``
     - ``laboratory.py``
   * - ``acoustic_resonance``
     - ``laboratory.py``
   * - ``AdaptiveResult``
     - —
   * - ``adjoint_gradient``
     - —
   * - ``AffineElements``
     - ``builder.py``, ``equations.py``, ``thermal_history.py``
   * - ``AnisotropicMaterial``
     - ``builder.py``
   * - ``AssemblyPlan``
     - —
   * - ``available_backends``
     - —
   * - ``beam_signal``
     - —
   * - ``BlochBands3D``
     - —
   * - ``box_mesh``
     - —
   * - ``BoxPoisson``
     - ``laboratory.py``
   * - ``CAD``
     - ``assembly.py``
   * - ``carrier_transport``
     - —
   * - ``chromatic_dispersion``
     - —
   * - ``connect_ports``
     - ``laboratory.py``
   * - ``ConstrainedSystem``
     - ``equations.py``, ``thermal_history.py``
   * - ``ConvergenceStudy``
     - —
   * - ``CoupledState``
     - —
   * - ``CoupledSystem``
     - ``laboratory.py``
   * - ``crossing_events``
     - ``channel.py``
   * - ``CurrentSolver``
     - ``builder.py``, ``studio.py``, ``volume.py``
   * - ``delaunay_mesh``
     - —
   * - ``design_focus``
     - ``server.py``
   * - ``DesignResult``
     - —
   * - ``DiffusionSolver``
     - —
   * - ``dispersion``
     - —
   * - ``dispersion_slope``
     - —
   * - ``distributed_cg``
     - —
   * - ``drude_lorentz``
     - —
   * - ``duct_flow``
     - —
   * - ``eigenmode_expansion``
     - ``studio.py``
   * - ``ElasticResult``
     - —
   * - ``ElasticSolid``
     - ``volume.py``
   * - ``ElectricalProperties``
     - ``builder.py``, ``studio.py``
   * - ``ElectrostaticSolver``
     - ``builder.py``, ``studio.py``, ``volume.py``
   * - ``ElementOperator``
     - —
   * - ``EMEResult``
     - —
   * - ``EnthalpyHeat``
     - —
   * - ``extrude_channel``
     - ``channel.py``
   * - ``fiber_mesh``
     - —
   * - ``FieldTransfer``
     - —
   * - ``flow_cell``
     - ``channel.py``
   * - ``FlowResult``
     - —
   * - ``focused_flow``
     - —
   * - ``FreeSpaceResult``
     - —
   * - ``from_gmsh``
     - —
   * - ``from_tetrahedra``
     - —
   * - ``FunctionSpace``
     - ``builder.py``, ``channel.py``, ``mesh.py``, ``volume.py``
   * - ``gaussian_sheet``
     - —
   * - ``GeometricMultigrid``
     - —
   * - ``geometries``
     - —
   * - ``goal_refine``
     - —
   * - ``group_index``
     - —
   * - ``GuidedPorts``
     - —
   * - ``laminar_flow``
     - ``laboratory.py``
   * - ``LinearResult``
     - —
   * - ``LinearSolver``
     - —
   * - ``magnetostatic_2d``
     - ``laboratory.py``
   * - ``Material``
     - —
   * - ``material_library``
     - —
   * - ``MaxwellGeometry``
     - —
   * - ``MaxwellSolver``
     - ``studio.py``
   * - ``MaxwellVolume``
     - ``volume.py``
   * - ``Microring``
     - ``laboratory.py``, ``server.py``
   * - ``MixedSpace``
     - ``equations.py``
   * - ``mueller_matrix``
     - ``laboratory.py``
   * - ``MultiphysicsMaterial``
     - ``builder.py``, ``studio.py``
   * - ``Octree``
     - —
   * - ``optimize_design``
     - —
   * - ``optimize_pml``
     - —
   * - ``parameter_sweep``
     - —
   * - ``PDEProblem``
     - —
   * - ``PDEState``
     - —
   * - ``PhotothermalResult``
     - —
   * - ``PlanarMaxwell``
     - ``laboratory.py``
   * - ``PMLResult``
     - —
   * - ``polarization_far_field``
     - —
   * - ``PortDesign``
     - —
   * - ``PortOptimizer``
     - ``laboratory.py``
   * - ``propagate_envelope``
     - —
   * - ``radial_stretch``
     - —
   * - ``rectangle_mesh``
     - ``laboratory.py``, ``studio.py``
   * - ``refinement_estimate``
     - —
   * - ``Resonances``
     - —
   * - ``retarder``
     - ``laboratory.py``
   * - ``robust_front``
     - ``laboratory.py``
   * - ``Rotation``
     - ``studio.py``
   * - ``Sample``
     - —
   * - ``Scattering3D``
     - —
   * - ``scattering_polarimetry``
     - —
   * - ``SchwarzSolver``
     - —
   * - ``sector_mesh``
     - —
   * - ``sensitivity``
     - —
   * - ``SensitivityResult``
     - —
   * - ``shape_gradient``
     - —
   * - ``sheath_study``
     - ``laboratory.py``
   * - ``solve_bloch_3d``
     - ``bands.py``
   * - ``solve_diffusion``
     - —
   * - ``solve_goal``
     - —
   * - ``solve_kerr_mode``
     - —
   * - ``solve_maxwell_3d``
     - ``volume.py``
   * - ``solve_mode_adaptive``
     - —
   * - ``solve_modes``
     - —
   * - ``solve_photothermal``
     - ``volume.py``
   * - ``solve_scattering_3d``
     - ``volume.py``
   * - ``solve_tem_network``
     - ``volume.py``
   * - ``solve_vector_modes``
     - —
   * - ``SparseLU``
     - —
   * - ``SparseMatrix``
     - —
   * - ``StaticField``
     - —
   * - ``sweep_maxwell_3d``
     - —
   * - ``sweep_vector_modes``
     - —
   * - ``SweepDataset``
     - —
   * - ``TEMNetwork``
     - —
   * - ``TetrahedralMesh``
     - —
   * - ``thermal_topology``
     - —
   * - ``ThermalDesign``
     - —
   * - ``ThermalProperties``
     - ``builder.py``, ``studio.py``
   * - ``ThermalSolver``
     - ``builder.py``, ``studio.py``, ``volume.py``
   * - ``trace_particles``
     - ``channel.py``
   * - ``track_modes``
     - ``builder.py``, ``studio.py``
   * - ``turbulent_channel``
     - ``channel.py``
   * - ``VectorModes``
     - —
   * - ``VectorResonances``
     - —
   * - ``VerificationCheck``
     - —
   * - ``VerificationResult``
     - —
   * - ``verify_modes``
     - —
   * - ``verify_network``
     - ``volume.py``
   * - ``verify_ports``
     - —
   * - ``verify_scattering``
     - —
   * - ``Waveguide``
     - ``builder.py``, ``refinement.py``
   * - ``WaveguideMesh``
     - —
   * - ``yee_pulse``
     - ``laboratory.py``
