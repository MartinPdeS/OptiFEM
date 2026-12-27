"""Public electrostatics models and solvers."""

from .multiphysics import ElectrostaticSolver, ElectricalProperties, CurrentSolver, MultiphysicsMaterial, StaticField

__all__ = [
    "CurrentSolver",
    "ElectricalProperties",
    "ElectrostaticSolver",
    "MultiphysicsMaterial",
    "StaticField",
]
