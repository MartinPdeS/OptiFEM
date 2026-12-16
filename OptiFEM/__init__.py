"""Finite elements for optical diffusion and guided modes."""

from ._version import __version__
from .space import AssemblyPlan, FunctionSpace, SparseLU, SparseMatrix, LinearSolver, ElementOperator
from .forms import AffineElements
from .refinement import Octree, delaunay_mesh
from .materials import Material, material_library
from .waveguide import Waveguide, WaveguideMesh, ConvergenceStudy, parameter_sweep
from .maxwell import MaxwellSolver, sweep_vector_modes, VectorModes, solve_vector_modes, dispersion, group_index
from .meshes import rectangle_mesh, Sample, box_mesh, fiber_mesh, from_gmsh
from .solvers import AdaptiveResult, solve_mode_adaptive, DiffusionSolver, solve_diffusion, solve_modes

__all__ = [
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
    "sweep_vector_modes",
    "AffineElements",
    "Octree",
    "delaunay_mesh",
    "VectorModes",
    "solve_vector_modes",
    "dispersion",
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
