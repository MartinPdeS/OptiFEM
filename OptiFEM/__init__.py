"""Open-source finite element engine for optics and coupled physics."""

from ._native import ConvergenceError
from .time_domain import yee_pulse
from .polarimetry import mueller_matrix, scattering_polarimetry, retarder
from .box_solver import BoxPoisson
from .core.tetrahedra import TetrahedralMesh
from .bands3d import BlochBands3D, solve_bloch_3d
from .backends import available_backends
from ._version import __version__
from .space import AssemblyPlan, FunctionSpace, SparseLU, SparseMatrix, LinearSolver, ElementOperator
from .distributed import SweepDataset, distributed_cg
from .multigrid import GeometricMultigrid
from .forms import AffineElements
from .transport import duct_flow, carrier_transport
from .potential import acoustic_resonance, acoustic_pressure, magnetostatic_2d
from .mechanics import ElasticSolid, ElasticResult
from .material_design import MaterialResponse, material_response
from .mixed import MixedSpace, ConstrainedSystem, LinearResult
from .evolution import PDEProblem, PDEState
from .refinement import flux_metric, Octree, delaunay_mesh, goal_refine, solve_goal
from .tracking import adaptive_mode_sweep, track_modes, ModeSweepError
from .verification import estimate_mode_errors, refinement_estimate, verify_network, VerificationResult, VerificationCheck, verify_modes, verify_ports, verify_scattering
from .materials import AnisotropicMaterial, Material, material_library
from .multiphysics import ThermalProperties, ElectricalProperties, MultiphysicsMaterial, ThermalSolver, ElectrostaticSolver, CurrentSolver, StaticField
from .waveguide import Waveguide, WaveguideMesh, ConvergenceStudy, parameter_sweep
from .continuation import ModeTracker
from .maxwell import MaxwellSolver, sweep_vector_modes, VectorModes, solve_backward_modes, solve_vector_modes, dispersion, group_index, chromatic_dispersion, dispersion_slope
from .meshes import curve_inclusions, inclusion_mesh, rectangle_mesh, Sample, box_mesh, fiber_mesh, from_gmsh, from_tetrahedra
from .solvers import solve_kerr_mode, AdaptiveResult, solve_mode_adaptive, DiffusionSolver, solve_diffusion, solve_modes
from .optimization import DesignResult, adjoint_gradient, optimize_design, shape_gradient, robust_front
from .observable import observable_sensitivity, ObservableSensitivity
from .design import thermal_topology, ThermalDesign, sensitivity, SensitivityResult, PMLResult, optimize_pml
from .symmetry import Rotation, sector_mesh
from .eme import EMEPlan, EMEResult, adaptive_expansion, eigenmode_expansion
from .tube_fiber import nested_fiber_mesh, qualify_nested_fiber
from ._edge_system import plan_scattering_solver
from .scattering import FreeSpaceResult, solve_scattering_3d, polarization_far_field
from .fullwave import TEMNetwork, solve_tem_network, MaxwellGeometry, Scattering3D, solve_maxwell_3d, sweep_maxwell_3d
from .coupling import CoupledSystem, CoupledState, FieldTransfer
from .photonics import PlanarMaxwell, GuidedPorts, Resonances, connect_ports, drude_lorentz
from .photothermal import PhotothermalResult, solve_photothermal
from .cad import CAD
from .devices import CompactCircuit, fit_circuit, port_sweep, polarization_block, optimize_volume_port
from .resonator import MaxwellVolume, VectorResonances, radial_stretch, gaussian_sheet
from .focusing import cytometer, sheath_study, beam_signal, design_focus
from .wake import channel_wake
from .flowcell import turbulent_channel, extrude_channel, focused_flow, crossing_events, trace_particles, flow_cell
from .interfaces import droplet_step, membrane_step
from .continuum import EnthalpyHeat, FlowClosure, FlowResult, laminar_flow
from .fluidics import sst_step, modal_wall_step, particle_force_density, particle_force, compliant_channel_step, suspension_step, sliding_wall_step
from .inverse_design import PortOptimizer, PortDesign
from .schwarz import SchwarzSolver
from .envelope import propagate_envelope
from .ring import Microring
from . import geometries

from .equations import reaction_diffusion, reaction_system

from .studies import Model, StudyResult, SolverPlan, verify_checks
from .results import ResultStore
from .exchange import compare, read_mphtxt, read_parameters

from .maxwell import solve_adjoint_modes
from .hollow_core import hollow_core_reference, qualify_hollow_core, hollow_core_mode

__all__ = [
    "solve_adjoint_modes",
    "hollow_core_reference",
    "hollow_core_mode",
    "qualify_hollow_core",
    "Model",
    "StudyResult",
    "SolverPlan",
    "verify_checks",
    "ResultStore",
    "compare",
    "read_mphtxt",
    "read_parameters",
    "ConvergenceError",
    "reaction_diffusion",
    "reaction_system",
    "cytometer",
    "yee_pulse",
    "goal_refine",
    "solve_goal",
    "mueller_matrix",
    "scattering_polarimetry",
    "retarder",
    "BoxPoisson",
    "TetrahedralMesh",
    "from_tetrahedra",
    "DesignResult",
    "adjoint_gradient",
    "shape_gradient",
    "optimize_design",
    "robust_front",
    "BlochBands3D",
    "solve_bloch_3d",
    "CAD",
    "MaxwellVolume",
    "CompactCircuit",
    "fit_circuit",
    "port_sweep",
    "polarization_block",
    "optimize_volume_port",
    "VectorResonances",
    "EnthalpyHeat",
    "FlowResult",
    "FlowClosure",
    "droplet_step",
    "membrane_step",
    "suspension_step",
    "particle_force",
    "particle_force_density",
    "sst_step",
    "modal_wall_step",
    "sliding_wall_step",
    "compliant_channel_step",
    "focused_flow",
    "crossing_events",
    "extrude_channel",
    "flow_cell",
    "channel_wake",
    "turbulent_channel",
    "sheath_study",
    "beam_signal",
    "design_focus",
    "trace_particles",
    "laminar_flow",
    "PortOptimizer",
    "PortDesign",
    "SchwarzSolver",
    "propagate_envelope",
    "Microring",
    "radial_stretch",
    "gaussian_sheet",
    "CoupledSystem",
    "CoupledState",
    "FieldTransfer",
    "PlanarMaxwell",
    "GuidedPorts",
    "Resonances",
    "connect_ports",
    "drude_lorentz",
    "solve_photothermal",
    "PhotothermalResult",
    "GeometricMultigrid",
    "PDEProblem",
    "PDEState",
    "available_backends",
    "geometries",
    "FreeSpaceResult",
    "polarization_far_field",
    "plan_scattering_solver",
    "solve_scattering_3d",
    "Scattering3D",
    "solve_maxwell_3d",
    "TEMNetwork",
    "solve_tem_network",
    "verify_network",
    "refinement_estimate",
    "distributed_cg",
    "SweepDataset",
    "MaxwellGeometry",
    "sweep_maxwell_3d",
    "ThermalProperties",
    "ElectricalProperties",
    "MultiphysicsMaterial",
    "ThermalSolver",
    "ElectrostaticSolver",
    "CurrentSolver",
    "StaticField",
    "EMEResult",
    "EMEPlan",
    "adaptive_expansion",
    "nested_fiber_mesh",
    "qualify_nested_fiber",
    "eigenmode_expansion",
    "Rotation",
    "sector_mesh",
    "sensitivity",
    "observable_sensitivity",
    "ObservableSensitivity",
    "SensitivityResult",
    "PMLResult",
    "optimize_pml",
    "adaptive_mode_sweep",
    "ModeTracker",
    "ModeSweepError",
    "estimate_mode_errors",
    "track_modes",
    "VerificationResult",
    "VerificationCheck",
    "verify_modes",
    "verify_ports",
    "verify_scattering",
    "AnisotropicMaterial",
    "Material",
    "material_library",
    "Waveguide",
    "WaveguideMesh",
    "ConvergenceStudy",
    "parameter_sweep",
    "MaxwellSolver",
    "FunctionSpace",
    "AssemblyPlan",
    "rectangle_mesh",
    "curve_inclusions",
    "inclusion_mesh",
    "sweep_vector_modes",
    "AffineElements",
    "acoustic_resonance",
    "acoustic_pressure",
    "magnetostatic_2d",
    "thermal_topology",
    "ThermalDesign",
    "duct_flow",
    "carrier_transport",
    "solve_kerr_mode",
    "ElasticSolid",
    "MaterialResponse",
    "material_response",
    "ElasticResult",
    "MixedSpace",
    "ConstrainedSystem",
    "LinearResult",
    "Octree",
    "flux_metric",
    "delaunay_mesh",
    "VectorModes",
    "solve_vector_modes",
    "solve_backward_modes",
    "dispersion",
    "chromatic_dispersion",
    "dispersion_slope",
    "group_index",
    "SparseLU",
    "LinearSolver",
    "ElementOperator",
    "SparseMatrix",
    "DiffusionSolver",
    "Sample",
    "AdaptiveResult",
    "solve_mode_adaptive",
    "box_mesh",
    "fiber_mesh",
    "from_gmsh",
    "solve_diffusion",
    "solve_modes",
    "__version__",
]
