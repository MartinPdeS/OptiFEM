"""Public electromagnetics models and solvers."""

from .scattering import FreeSpaceResult, solve_scattering_3d, polarization_far_field
from .fullwave import MaxwellGeometry, Scattering3D, solve_maxwell_3d, sweep_maxwell_3d, TEMNetwork, solve_tem_network
from .devices import CompactCircuit, fit_circuit, port_sweep, polarization_block, optimize_volume_port
from .resonator import MaxwellVolume, VectorResonances

__all__ = [
    "CompactCircuit",
    "fit_circuit",
    "port_sweep",
    "polarization_block",
    "optimize_volume_port",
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
