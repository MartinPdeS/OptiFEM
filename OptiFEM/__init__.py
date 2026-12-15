"""Finite elements for optical diffusion and scalar guided modes."""

from ._version import __version__
from .space import FunctionSpace, SparseLU, SparseMatrix
from .meshes import Sample, box_mesh, fiber_mesh, from_gmsh
from .solvers import AdaptiveResult, solve_mode_adaptive, DiffusionSolver, solve_diffusion, solve_modes

__all__ = [
    "FunctionSpace",
    "SparseLU",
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
