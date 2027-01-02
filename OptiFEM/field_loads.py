"""One-way field transfers on 3D linear tetrahedra, in SI units."""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .core.arrays import _real, _numeric
from .forms import AffineElements
from .mixed import ConstrainedSystem
from .multiphysics import ThermalSolver
from .space import FunctionSpace


@dataclass(frozen=True)
class ACResult:
    """Peak phasors with exp(+iωt), cell losses in W/m³ and inward terminal currents in A."""

    mesh: FunctionSpace
    potential: np.ndarray
    electric_field: np.ndarray
    current_density: np.ndarray
    heating: np.ndarray
    currents: dict
    complex_power: complex

    def heat(self, *, conductivity, temperatures, convection=None):
        """Transfer cycle-averaged losses to steady heat with fixed K and optional face (W/m²/K, K) films."""
        if not temperatures and not convection:
            raise ValueError("Provide a heat sink")
        thermal = ThermalSolver(mesh=self.mesh, conductivity=conductivity)
        for face, value in temperatures.items():
            thermal.set_temperature(boundary=face, temperature=value)
        for face, (film, ambient) in (convection or {}).items():
            if not np.isfinite(film) or film <= 0 or face in temperatures:
                raise ValueError("Use positive films on unconstrained faces")
            thermal.set_robin(boundary=face, coefficient=film, ambient=ambient)
        thermal.add_heat_source(power_density=self.heating)
        return thermal.solve()


def ac_conduction(*, mesh, frequency, conductivity, permittivity, terminals, loss_tangent=0):
    """Solve electroquasistatic conduction on P1 tetrahedra with insulated free faces.

    Supply frequency in Hz, absolute permittivity in F/m and conductivity in S/m.
    Material inputs may be scalar or per cell. Map disjoint exterior planes to
    peak complex volts. Magnetic induction and wave propagation are neglected.
    """
    if mesh.cells.shape[1] != 4 or mesh.points.shape[1] != 3 or len(terminals) < 2:
        raise ValueError("Provide linear tetrahedra and at least two terminals")
    if not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("Use a positive frequency in Hz")
    sigma, eps, tangent = (np.broadcast_to(_real(values=x, name="material"), (len(mesh.cells),)) for x in (conductivity, permittivity, loss_tangent))
    if (sigma < 0).any() or (eps <= 0).any() or (tangent < 0).any():
        raise ValueError("Require passive materials and positive permittivity")
    susceptance = 2 * np.pi * frequency * eps
    admittance = sigma + susceptance * (tangent + 1j)
    groups = {name: np.unique(mesh.boundary_facets[mesh.face_indices(name=name)]) for name in terminals}
    nodes = np.concatenate(list(groups.values()))
    if any(not len(ids) for ids in groups.values()) or len(np.unique(nodes)) != len(nodes):
        raise ValueError("Terminals must be nonempty and disjoint")
    volts = _numeric(values=list(terminals.values()), name="terminal voltages")
    if volts.ndim != 1:
        raise ValueError("Supply one phasor per terminal")
    prescribed = np.repeat(volts, [len(ids) for ids in groups.values()])
    matrix = mesh.stiffness(coefficient=admittance)
    solved = ConstrainedSystem(matrix=matrix, dofs=nodes, values=prescribed).solve(rhs=np.zeros(len(mesh.points), complex))
    field = -AffineElements(space=mesh).gradient(values=solved.values)
    currents = {name: solved.residual[ids].sum() for name, ids in groups.items()}
    power = 0.5 * np.vdot(list(currents.values()), volts)
    heating = 0.5 * admittance.real * np.sum(abs(field) ** 2, axis=1)
    return ACResult(mesh, solved.values, field, admittance[:, None] * field, heating, currents, power)


@dataclass(frozen=True)
class WallLoad:
    """Fluid force on a wall in N and facet-average stresses in Pa."""

    points: np.ndarray
    nodes: np.ndarray
    force: np.ndarray
    pressure: np.ndarray
    shear: np.ndarray
    traction: np.ndarray
    normal: np.ndarray

    def transfer(self, *, solid, face):
        """Map forces onto coincident opposite planar nodes without changing resultant or moment."""
        nodes = np.unique(solid.boundary_facets[solid.face_indices(name=face)])
        target = solid.points[nodes]
        if len(nodes) != len(self.nodes) or solid.cells.shape[1] != 4 or solid.points.shape[1] != 3:
            raise ValueError("Require matching P1 wall nodes")
        source = self.points[self.nodes]
        a, b = np.lexsort(source.T), np.lexsort(target.T)
        if not np.array_equal(source[a], target[b]) or np.dot(solid.points.mean(0) - source[0], self.normal) <= 0:
            raise ValueError("Require coincident wall nodes and an opposite solid")
        result = np.zeros_like(solid.points)
        result[nodes[b]] = self.force[self.nodes[a]]
        return result


def wall_load(*, mesh, flow, face, viscosity, outside_pressure=0.0):
    """Integrate fluid-on-solid traction on a planar P1 wall using gauge pressures in Pa.

    Use the flow closure's cell viscosity if present, otherwise viscosity in Pa s.
    The pressure load uses the consistent triangle mass matrix. Report tangential
    wall shear separately from pressure and viscous normal stress.
    """
    if mesh.points.shape[1] != 3 or mesh.cells.shape[1] != 4 or face not in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
        raise ValueError("Use a bounding plane of a P1 tetrahedral mesh")
    facets = mesh.face_indices(name=face)
    if not len(facets):
        raise ValueError("Empty wall")
    triangles = mesh.boundary_facets[facets]
    nodes = np.unique(triangles)
    normal = np.eye(3)["xyz".index(face[0])] * (1 if face.endswith("max") else -1)
    on_wall = np.zeros(len(mesh.points), bool)
    on_wall[nodes] = True
    mask = on_wall[mesh.cells]
    owners = {tuple(sorted(mesh.cells[i, mask[i]])): i for i in np.flatnonzero(mask.sum(1) == 3)}
    adjacent = [owners[tuple(sorted(t))] for t in triangles]
    mu = _real(values=viscosity if flow.effective_viscosity is None else flow.effective_viscosity, name="viscosity")
    mu = np.broadcast_to(mu, (len(mesh.cells),))[adjacent]
    pressure = _real(values=flow.pressure, name="pressure")
    velocity = _real(values=flow.velocity, name="velocity")
    if (mu <= 0).any() or pressure.shape != (len(mesh.points),) or velocity.shape != mesh.points.shape or not np.isfinite(outside_pressure):
        raise ValueError("Invalid viscosity, pressure or flow dimensions")
    p = pressure[triangles] - outside_pressure
    gradient = AffineElements(space=mesh).gradient(values=velocity)[adjacent]
    viscous = -mu[:, None] * ((gradient + gradient.swapaxes(1, 2)) @ normal)
    shear = viscous - (viscous @ normal)[:, None] * normal
    traction = p.mean(1)[:, None] * normal + viscous
    local = (p.sum(1)[:, None] + p)[:, :, None] * normal / 12 + viscous[:, None, :] / 3
    force = np.zeros_like(mesh.points)
    np.add.at(force, triangles, mesh.boundary_measures[facets, None, None] * local)
    return WallLoad(mesh.points, nodes, force, p.mean(1), shear, traction, normal)


def thermal_stress(*, solid, thermal, expansion, reference, wall=None, face=None, body_force=None, tractions=None):
    """Combine static thermal strain, wall loading, bulk forces and external tractions.

    Supply a steady thermal field on the solid mesh, expansion coefficients in
    1/K and stress-free temperature in K. The optional wall is a WallLoad from
    an adjacent fluid mesh. Its force is applied to the specified solid face.
    """
    thermal.check_mesh(space=solid.space)
    if thermal.kind != "thermal" or not np.isfinite(reference) or reference < 0:
        raise ValueError("Require a temperature field and a finite reference in K")
    if (wall is None) != (face is None):
        raise ValueError("Supply both wall load and solid face")
    return solid.solve(temperature_change=thermal.cell_values - reference, expansion=expansion, nodal_force=None if wall is None else wall.transfer(solid=solid.space, face=face), body_force=body_force, tractions=tractions)


def surface_forces(*, mesh, flow, facets, viscosity):
    """Integrate fluid-on-solid forces (N) on curved P1 tetrahedral walls.

    Facets index the fluid boundary. Orient each normal away from its owning
    fluid cell. Return consistent nodal loads in the fluid node numbering.
    """
    facets = np.asarray(facets)
    if mesh.cells.shape[1] != 4 or mesh.points.shape[1] != 3 or facets.ndim != 1 or not facets.size or facets.dtype.kind not in "iu" or facets.min() < 0 or facets.max() >= len(mesh.boundary_facets) or len(np.unique(facets)) != len(facets):
        raise ValueError("Select distinct boundary facets of a P1 tetrahedral mesh")
    triangles = mesh.boundary_facets[facets]
    wall = np.zeros(len(mesh.points), dtype=bool)
    wall[triangles] = True
    owners = {}
    for i in np.flatnonzero(wall[mesh.cells].sum(axis=1) >= 3):
        for face in combinations(mesh.cells[i], 3):
            owners[tuple(sorted(face))] = i
    adjacent = [owners[tuple(sorted(face))] for face in triangles]
    a, b, c = mesh.points[triangles].transpose(1, 0, 2)
    area = mesh.boundary_measures[facets]
    normal = np.cross(b - a, c - a) / (2 * area[:, None])
    outward = a - mesh.points[mesh.cells[adjacent]].mean(axis=1)
    normal[(normal * outward).sum(axis=1) < 0] *= -1

    mu = _real(values=viscosity if flow.effective_viscosity is None else flow.effective_viscosity, name="viscosity")
    mu = np.broadcast_to(mu, (len(mesh.cells),))[adjacent]
    pressure = _real(values=flow.pressure, name="pressure")
    velocity = _real(values=flow.velocity, name="velocity")
    if (mu <= 0).any() or pressure.shape != (len(mesh.points),) or velocity.shape != mesh.points.shape:
        raise ValueError("Invalid viscosity, pressure or flow dimensions")
    gradient = AffineElements(space=mesh).gradient(values=velocity)[adjacent]
    viscous = -mu[:, None] * np.einsum("ijk,ik->ij", gradient + gradient.swapaxes(1, 2), normal)
    p = pressure[triangles]
    local = (p.sum(axis=1)[:, None] + p)[:, :, None] * normal[:, None, :] / 12 + viscous[:, None, :] / 3
    forces = np.zeros_like(mesh.points)
    np.add.at(forces, triangles, area[:, None, None] * local)
    return forces
