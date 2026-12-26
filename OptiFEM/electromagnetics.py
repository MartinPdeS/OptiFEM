"""Public electromagnetics models and solvers."""

from .scattering import FreeSpaceResult, solve_scattering_3d, polarization_far_field
from .fullwave import MaxwellGeometry, Scattering3D, solve_maxwell_3d, sweep_maxwell_3d, TEMNetwork, solve_tem_network
from .resonator import MaxwellVolume, VectorResonances

__all__ = [
    "FreeSpaceResult",
    "MaxwellGeometry",
    "MaxwellVolume",
    "Scattering3D",
    "TEMNetwork",
    "VectorResonances",
    "polarization_far_field",
    "solve_maxwell_3d",
    "solve_scattering_3d",
    "solve_tem_network",
    "sweep_maxwell_3d",
]
