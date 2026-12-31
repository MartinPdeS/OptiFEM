"""Public fluidics models and solvers."""

from itertools import product
import numpy as np
from .mixed import ConstrainedSystem
from .core.operators import SparseMatrix
from .forms import AffineElements
from .space import FunctionSpace
from .coupling import _locate
from .core.arrays import _magnitude, _real
from .interfaces import droplet_step, membrane_step
from .continuum import FlowClosure, FlowResult, laminar_flow
from .flowcell import turbulent_channel, extrude_channel, focused_flow, crossing_events, trace_particles, flow_cell
from .wake import channel_wake
from .transport import duct_flow
from ._native import ConvergenceError

__all__ = [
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
    "FlowResult",
    "channel_wake",
    "crossing_events",
    "duct_flow",
    "extrude_channel",
    "flow_cell",
    "focused_flow",
    "laminar_flow",
    "trace_particles",
    "turbulent_channel",
]


def suspension_step(*, mesh, previous, positions, velocities, diameter, particle_density, stiffness, dt, viscosity, density, boundary_velocity, temperature=None, rng=None, external_force=0, **options) -> dict[str, object]:
    """Advance polydisperse spheres with Stokes drag, pair repulsion and momentum feedback.

    Parameters
    ----------
    mesh, previous, boundary_velocity, density, viscosity, dt
        Tetrahedral domain and transient flow inputs in SI units.
    positions, velocities : array_like
        Particle centers (m) and velocities (m/s), shape (N,3).
    diameter, particle_density : float or array_like
        Sphere diameters (m) and densities (kg/m³), scalar or one per sphere.
    stiffness : float
        Linear contact stiffness (N/m).
    temperature, rng : optional
        Temperature in K and persistent NumPy Generator for Langevin impulses.
    external_force : array_like
        Applied particle forces in N, broadcastable to (N,3).
    **options
        Additional flow settings including outlet or closure.

    Returns
    -------
    dict
        Updated flow, positions, velocities and nodal reaction (N).
        First-order partitioned update. Low slip Reynolds number, point drag,
        no lubrication, wall collisions or finite-volume exclusion. Centers
        must remain inside the domain. Contact candidates come from adjacent diameter-wide bins.
    """
    previous = _magnitude(previous, "m/s")
    positions = _magnitude(positions, "m")
    velocities = _magnitude(velocities, "m/s")
    diameter = _magnitude(diameter, "m")
    particle_density = _magnitude(particle_density, "kg/m**3")
    stiffness = _magnitude(stiffness, "N/m")
    dt = _magnitude(dt, "s")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    boundary_velocity = _magnitude(boundary_velocity, "m/s")
    temperature = _magnitude(temperature, "K")
    external_force = _magnitude(external_force, "N")
    centers = _real(values=positions, name="particle positions")
    speed = _real(values=velocities, name="particle velocity")
    fluid = _real(values=previous, name="previous flow")
    if mesh.points.shape[1] != 3 or centers.ndim != 2 or centers.shape[1] != 3 or not len(centers) or centers.shape != speed.shape or fluid.shape != mesh.points.shape:
        raise ValueError("Match 3D particle centers, velocities and mesh nodes.")
    sizes = np.broadcast_to(_real(values=diameter, name="diameter"), (len(speed),))
    densities = np.broadcast_to(_real(values=particle_density, name="particle density"), sizes.shape)
    if min(sizes.min(), densities.min()) <= 0 or not all(0 < x < np.inf for x in (stiffness, dt, viscosity, density)):
        raise ValueError("Supply positive finite particle and fluid properties.")
    mass = densities[:, None] * np.pi * sizes[:, None] ** 3 / 6
    if dt * np.sqrt(2 * stiffness / mass.min()) > 0.25:
        raise ValueError("Reduce the time step to resolve elastic contact.")
    bin_width = sizes.max()
    cells, weights = _locate(source=mesh, points=centers)
    ids = mesh.cells[cells]
    carrier = np.einsum("ni,nij->nj", weights, fluid[ids])
    contact = np.zeros_like(speed, dtype=float)
    bins = {}
    neighbors = list(product((-1, 0, 1), repeat=3))
    for i, center in enumerate(centers):
        x, y, z = (int(value) for value in np.floor(center / bin_width))
        near = [j for dx, dy, dz in neighbors for j in bins.get((x + dx, y + dy, z + dz), ())]
        bins.setdefault((x, y, z), []).append(i)
        if not near:
            continue
        delta = center - centers[near]
        distances = np.linalg.norm(delta, axis=1)
        if np.any(distances == 0):
            raise ValueError("Coincident centers have no contact direction.")
        spacing = (sizes[i] + sizes[near]) / 2
        touching = np.flatnonzero(distances < spacing)
        forces = stiffness * (spacing[touching] / distances[touching] - 1)[:, None] * delta[touching]
        contact[i] += forces.sum(axis=0)
        contact[np.asarray(near)[touching]] -= forces
    drag = 3 * np.pi * viscosity * sizes[:, None]
    applied = _real(values=external_force, name="particle forces")
    thermal = np.zeros_like(contact)
    if temperature is not None:
        if not isinstance(rng, np.random.Generator) or not 0 < temperature < np.inf:
            raise ValueError("Use a positive temperature and a persistent random generator.")
        # Discrete fluctuation-dissipation for implicit drag: at equilibrium
        # (mass+dt*drag)^2 Var(v) = mass^2 Var(v) + Var(impulse).
        thermal = rng.normal(size=speed.shape) * np.sqrt(1.380649e-23 * temperature * drag * (2 / dt + drag / mass))
    updated = (mass * speed + dt * (contact + applied + thermal + drag * carrier)) / (mass + dt * drag)
    if np.any(np.linalg.norm(updated, axis=1) * dt > 0.2 * sizes):
        raise ValueError("Reduce the time step to resolve particle displacement.")
    moved = centers + dt * updated
    _locate(source=mesh, points=moved)
    reaction = np.zeros_like(fluid, dtype=float)
    np.add.at(reaction, ids, weights[:, :, None] * (drag * (updated - carrier) - thermal)[:, None, :])
    flow = laminar_flow(mesh=mesh, previous=fluid, dt=dt, density=density, viscosity=viscosity, boundary_velocity=boundary_velocity, nodal_force=reaction, **options)
    return dict(flow=flow, positions=moved, velocities=updated, reaction=reaction)


def sliding_wall_step(*, mesh, previous, dt, viscosity, density, wall, direction, mass, stiffness, damping, displacement, speed, drive, closure=None) -> dict[str, object]:
    """Couple a tangential mass–spring–damper wall to a closed 3D cavity.

    Parameters
    ----------
    mesh, previous, dt, viscosity, density
        Tetrahedral domain and transient SI flow inputs.
    wall, direction
        Axis face name and Cartesian unit tangent. The perimeter stays fixed.
    mass, stiffness, damping, displacement, speed, drive : float
        Wall mode mass (kg), stiffness (N/m), damping (N s/m), initial position
        (m), velocity (m/s) and applied force (N).
    closure : FlowClosure, optional
        Viscous closure. Uses Newtonian symmetric stress by default.

    Returns
    -------
    dict
        Backward Euler displacement, velocity, fluid force and flow solution.
        Single tangential mode on fixed geometry, without normal motion.
    """
    previous = _magnitude(previous, "m/s")
    dt = _magnitude(dt, "s")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    mass = _magnitude(mass, "kg")
    stiffness = _magnitude(stiffness, "N/m")
    damping = _magnitude(damping, "N*s/m")
    displacement = _magnitude(displacement, "m")
    speed = _magnitude(speed, "m/s")
    drive = _magnitude(drive, "N")
    tangent = _real(values=direction, name="wall direction")
    if mesh.points.shape[1] != 3 or wall not in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max") or tangent.shape != (3,) or not np.isclose(np.linalg.norm(tangent), 1) or abs(tangent["xyz".index(wall[0])]) > 1e-12:
        raise ValueError("Choose a planar wall and a unit tangent.")
    if not np.isfinite([mass, stiffness, damping, displacement, speed, drive, dt]).all() or min(mass, dt) <= 0 or min(stiffness, damping) < 0:
        raise ValueError("Check wall dynamics.")
    facets = mesh.boundary_facets
    selected = mesh.face_indices(name=wall)
    nodes = np.setdiff1d(facets[selected], np.delete(facets, selected, axis=0))
    if not len(nodes):
        raise ValueError("Resolve the wall interior.")
    boundary = np.unique(facets)
    shape = np.zeros_like(mesh.points)
    shape[nodes] = tangent

    def reaction(trial):
        flow = laminar_flow(mesh=mesh, previous=previous, dt=dt, viscosity=viscosity, density=density, boundary_velocity=trial * shape[boundary], closure=closure or FlowClosure(model="newtonian"))
        return mesh, flow, -float(flow.reactions[nodes].sum(axis=0) @ tangent)

    return _wall_balance(reaction=reaction, mass=mass, stiffness=stiffness, damping=damping, displacement=displacement, speed=speed, drive=drive, dt=dt)


def compliant_channel_step(*, mesh, previous, dt, viscosity, density, mode, mass, stiffness, damping, displacement, speed, drive=0, boundary_velocity=0, outlet="x_max", closure=None) -> dict[str, object]:
    """Advance a flexible 3D channel by one implicit fluid–structure step.

    Parameters
    ----------
    mesh, previous
        Undeformed reference tetrahedral space and preceding physical nodal
        velocity (N,3) in m/s, ordered by the same vertices on every step.
    dt, viscosity, density : float
        Time step in s, viscosity in Pa s and fluid density in kg/m³.
    mode : array_like
        Dimensionless (N,3) displacement shape including its extension into
        the fluid mesh. Set to zero on the fixed inlet and outlet.
    mass, stiffness, damping, displacement, speed, drive : float
        Modal mass (kg), stiffness (N/m), damping (N s/m), preceding amplitude
        (m), speed (m/s) and external generalized force (N).
    boundary_velocity, outlet
        Baseline velocity in m/s in sorted exterior node order, and fixed
        axis-aligned traction outlet. Use zero baseline at moving walls.
    closure : FlowClosure, optional
        Stress law. Defaults to symmetric Newtonian stress.

    Returns
    -------
    dict
        Deformed mesh, flow, displacement, speed and generalized fluid force.
        Uses one prescribed elastic mode and linear mesh motion. Check remote
        surface clearance independently. Connectivity must stay unchanged.
    """
    previous = _magnitude(previous, "m/s")
    dt = _magnitude(dt, "s")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    mass = _magnitude(mass, "kg")
    stiffness = _magnitude(stiffness, "N/m")
    damping = _magnitude(damping, "N*s/m")
    displacement = _magnitude(displacement, "m")
    speed = _magnitude(speed, "m/s")
    drive = _magnitude(drive, "N")
    boundary_velocity = _magnitude(boundary_velocity, "m/s")
    shape = _real(values=mode, name="elastic mode")
    if mesh.points.shape[1] != 3 or mesh.order != 1 or shape.shape != mesh.points.shape:
        raise ValueError("Provide a 3D wall mode on the linear reference mesh.")
    if not np.isfinite([mass, stiffness, damping, displacement, speed, drive, dt]).all() or min(mass, dt) <= 0 or min(stiffness, damping) < 0:
        raise ValueError("Check modal properties and time step.")
    boundary = np.unique(mesh.boundary_facets)
    fixed = mesh.boundary_facets[mesh.face_indices(name=outlet)]
    if np.any(shape[fixed]) or not np.any(shape[boundary]):
        raise ValueError("Move at least one wall node and keep the outlet fixed.")
    old = mesh.points + displacement * shape
    base = np.broadcast_to(_real(values=boundary_velocity, name="boundary velocity"), shape[boundary].shape)

    def reaction(trial):
        current = FunctionSpace(points=old + dt * trial * shape, cells=mesh.cells)
        flow = laminar_flow(mesh=current, previous_points=old, previous=previous, dt=dt, viscosity=viscosity, density=density, boundary_velocity=base + trial * shape[boundary], outlet=outlet, closure=closure or FlowClosure(model="newtonian"))
        return current, flow, -float(np.sum(flow.reactions[boundary] * shape[boundary]))

    return _wall_balance(reaction=reaction, mass=mass, stiffness=stiffness, damping=damping, displacement=displacement, speed=speed, drive=drive, dt=dt)


def _wall_balance(*, reaction, mass, stiffness, damping, displacement, speed, drive, dt):
    """Solve the scalar implicit structural balance with secant updates."""
    impedance = mass / dt + damping + dt * stiffness
    load = drive + mass * speed / dt - stiffness * displacement
    trial = speed
    prior = None
    for _ in range(15):
        current, flow, feedback = reaction(trial)
        residual = impedance * trial - load - feedback
        if abs(residual) <= 1e-7 * max(abs(load), abs(feedback), 1e-18):
            return dict(mesh=current, flow=flow, displacement=displacement + dt * trial, speed=trial, force=feedback)
        slope = impedance if prior is None else (residual - prior[1]) / (trial - prior[0])
        if not np.isfinite(slope) or slope == 0:
            break
        prior = trial, residual
        trial -= residual / slope
    raise ConvergenceError("Wall coupling did not converge. Reduce the time step.")


def particle_force(*, diameter, positions, acoustic_energy=0.0, contrast=0.0, wavelength=None, origin=0.0, field_gradient=None, permittivity=0.0, factor=0.0) -> np.ndarray:
    """Compute transverse standing-wave and dipole dielectrophoretic forces.

    Parameters
    ----------
    diameter, positions : array_like
        Scalar or per-particle diameters in metres and centers (N,2) or (N,3) in metres.
    acoustic_energy, contrast, wavelength, origin : float
        Energy density (J/m³), acoustic contrast, wavelength and pressure
        antinode y coordinate (m). Positive contrast attracts pressure nodes.
    field_gradient : array_like, optional
        Gradient of squared RMS electric field (V²/m³), broadcast to positions.
    permittivity, factor : float
        Absolute medium permittivity (F/m) and real Clausius–Mossotti factor.

    Returns
    -------
    ndarray
        Force (N, dimension) in newtons. Rayleigh and dipole approximations,
        ignoring streaming, interfaces and particle-induced field changes.
    """
    diameter = _magnitude(diameter, "m")
    positions = _magnitude(positions, "m")
    acoustic_energy = _magnitude(acoustic_energy, "J/m**3")
    contrast = _magnitude(contrast, "dimensionless")
    wavelength = _magnitude(wavelength, "m")
    origin = _magnitude(origin, "m")
    field_gradient = _magnitude(field_gradient, "V**2/m**3")
    permittivity = _magnitude(permittivity, "F/m")
    factor = _magnitude(factor, "dimensionless")
    points = _real(values=positions, name="positions")
    if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.isfinite([acoustic_energy, contrast, origin, permittivity, factor]).all() or acoustic_energy < 0:
        raise ValueError("Check positions and forcing parameters.")
    radii = np.broadcast_to(_real(values=diameter, name="diameter"), (len(points),)) / 2
    if np.any(radii <= 0):
        raise ValueError("Use positive diameters.")
    force = np.zeros_like(points, dtype=float)
    if acoustic_energy:
        if wavelength is None or not 0 < wavelength < np.inf or np.any(radii * 2 * np.pi / wavelength > 0.3):
            raise ValueError("Use a standing wave with ka ≤ 0.3.")
        k = 2 * np.pi / wavelength
        force[:, 1] = 4 * np.pi * radii**3 * k * acoustic_energy * contrast * np.sin(2 * k * (points[:, 1] - origin))
    if field_gradient is not None:
        if permittivity <= 0 or not -0.5 <= factor <= 1:
            raise ValueError("Check medium permittivity and polarization factor.")
        force += 2 * np.pi * permittivity * factor * radii[:, None] ** 3 * _real(values=field_gradient, name="field gradient")
    return force


def particle_force_density(*, mesh, pressure=None, density=1000, sound_speed=1500, compressibility_contrast=0, voltage=None, permittivity=0, factor=0) -> np.ndarray:
    """Recover a piecewise constant force per particle volume from solved fields.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear triangular or tetrahedral fluid mesh in metres.
    pressure : array_like, optional
        Peak complex pressure (Pa) per node. Density-matched Rayleigh particles.
    density, sound_speed, compressibility_contrast : float
        Fluid density (kg/m³), wave speed (m/s) and 1 - particle/fluid compressibility.
    voltage : array_like, optional
        RMS potential (V) per node, real or complex.
    permittivity, factor : float
        Medium permittivity (F/m) and real Clausius-Mossotti coefficient.

    Returns
    -------
    ndarray
        Force density (cells, dimension) in N/m³. The dipole approximation
        omits streaming and field feedback. Refine near sharp electrodes.
    """
    pressure = _magnitude(pressure, "Pa")
    density = _magnitude(density, "kg/m**3")
    sound_speed = _magnitude(sound_speed, "m/s")
    compressibility_contrast = _magnitude(compressibility_contrast, "dimensionless")
    voltage = _magnitude(voltage, "V")
    permittivity = _magnitude(permittivity, "F/m")
    factor = _magnitude(factor, "dimensionless")
    if pressure is None and voltage is None:
        raise ValueError("Provide a pressure or voltage field.")
    elements = AffineElements(space=mesh)
    energy = np.zeros(len(mesh.points))
    if pressure is not None:
        amplitude = np.asarray(pressure)
        if amplitude.shape != energy.shape or not np.isfinite(amplitude).all() or not np.isfinite([density, sound_speed, compressibility_contrast]).all() or min(density, sound_speed) <= 0:
            raise ValueError("Check acoustic field and fluid properties.")
        energy -= compressibility_contrast * abs(amplitude) ** 2 / (4 * density * sound_speed**2)
    if voltage is not None:
        if np.shape(voltage) != energy.shape or not 0 < permittivity < np.inf or not -0.5 <= factor <= 1:
            raise ValueError("Check RMS voltage and polarization.")
        electric = elements.gradient(values=voltage)
        vertices = mesh.points[mesh.cells]
        weights = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1]))
        power = np.sum(abs(electric) ** 2, axis=1)
        total = np.zeros_like(energy)
        volume = np.zeros_like(energy)
        for nodes in mesh.cells.T:
            np.add.at(total, nodes, weights * power)
            np.add.at(volume, nodes, weights)
        energy += 1.5 * permittivity * factor * total / volume
    return elements.gradient(values=energy)


def sst_step(*, mesh, velocity, kinetic, omega, distance, density, viscosity, dt, fixed=()) -> dict[str, object]:
    """Advance lagged SST-2003m transport on triangles or tetrahedra.

    Parameters
    ----------
    mesh, velocity
        Linear fluid mesh in m and nodal mean velocities (nodes,dimension) in m/s.
    kinetic, omega, distance
        Nodal k (m²/s²), specific dissipation (1/s) and wall distance (m).
        Supply k=0 and resolved near-wall omega at zero-distance nodes.
    density, viscosity, dt : float
        Fluid density (kg/m³), dynamic viscosity (Pa s) and time step (s).
    fixed : array_like
        Inlet and wall node indices retaining the input k and omega.
        Other boundaries use natural diffusive flux.

    Returns
    -------
    dict
        Updated nodal kinetic and omega plus a lagged cell viscosity closure
        for laminar_flow. First-order segregated transport with streamline
        diffusion. Examine positivity and time-step convergence before use.
    """
    velocity = _magnitude(velocity, "m/s")
    kinetic = _magnitude(kinetic, "m**2/s**2")
    omega = _magnitude(omega, "1/s")
    distance = _magnitude(distance, "m")
    density = _magnitude(density, "kg/m**3")
    viscosity = _magnitude(viscosity, "Pa*s")
    dt = _magnitude(dt, "s")
    fields = [_real(values=v, name="SST field") for v in (velocity, kinetic, omega, distance)]
    flow, energy, rate, wall = fields
    n = len(mesh.points)
    ids = np.asarray(fixed)
    if ids.size and (ids.dtype.kind not in "iu" or ids.ndim != 1 or ids.min() < 0 or ids.max() >= n):
        raise ValueError("Check prescribed nodes.")
    ids = ids.astype(int)
    if flow.shape != mesh.points.shape or any(v.shape != (n,) for v in fields[1:]) or min(rate) <= 0 or min(energy) < 0 or min(wall) < 0 or not all(0 < v < np.inf for v in (dt, density, viscosity)):
        raise ValueError("Check SST fields and time step.")
    if np.any(energy[wall == 0]) or not np.isin(np.flatnonzero(wall == 0), ids).all():
        raise ValueError("Prescribe zero wall energy and positive wall omega.")
    forms = AffineElements(space=mesh)
    cells = mesh.cells
    k, w, y = [v[cells].mean(1) for v in fields[1:]]
    if np.all(y <= 0):
        raise ValueError("Resolve the wall layer.")
    # Corner simplices can have only prescribed wall nodes. Their k and
    # eddy viscosity vanish and every transport row is constrained.
    y[y == 0] = y[y > 0].min()
    grad = forms.gradient(values=flow)
    shear = np.linalg.norm(grad + grad.swapaxes(1, 2), axis=(1, 2)) / np.sqrt(2)
    nu = viscosity / density
    cross = 2 * 0.856 * np.sum(forms.gradient(values=energy) * forms.gradient(values=rate), axis=1) / w
    viscous = 500 * nu / (y * y * w)
    turbulent = np.sqrt(k) / (0.09 * w * y)
    blend = np.tanh(np.minimum(np.maximum(turbulent, viscous), 4 * 0.856 * k / (np.maximum(cross, 1e-10) * y * y)) ** 4)
    limiter = np.tanh(np.maximum(2 * turbulent, viscous) ** 2)
    eddy = 0.31 * k / np.maximum(0.31 * w, shear * limiter)
    production = np.minimum(eddy * shear**2, 0.9 * k * w)
    cross *= 1 - blend
    drift = flow[cells].mean(1)
    stream = drift[:, :, None] * drift[:, None, :]
    stabilization = forms.tensor_stiffness(tensor=stream * dt * 0.5)
    # Lump storage and destruction together to avoid coupling the large
    # prescribed wall omega into neighbouring time derivatives.
    storage = mesh.integral_weights(coefficient=1 / dt)
    nodes = np.arange(n)
    common = forms.advection(velocity=drift) + stabilization

    def advance(*, old, diffusion, source, sink):
        operator = common + mesh.stiffness(coefficient=nu + eddy * diffusion) + SparseMatrix.from_coo(size=n, rows=nodes, columns=nodes, values=storage + mesh.integral_weights(coefficient=sink))
        load = storage * old + mesh.integral_weights(coefficient=source)
        return ConstrainedSystem(matrix=operator, dofs=ids, values=old[ids]).solve(rhs=load).values

    next_k = advance(old=energy, diffusion=1 - 0.15 * blend, source=production, sink=0.09 * w)
    next_w = advance(old=rate, diffusion=0.856 - 0.356 * blend, source=(0.44 + (5 / 9 - 0.44) * blend) * np.divide(production, eddy, out=np.zeros_like(k), where=eddy > 0) + np.maximum(cross, 0), sink=0.0828 * w - 0.0078 * blend * w - np.minimum(cross, 0) / w)
    if min(next_k) < 0 or min(next_w) <= 0:
        raise ValueError("Nonpositive SST state. Refine the mesh or reduce the step.")
    return dict(kinetic=next_k, omega=next_w, closure=FlowClosure(model="sst", eddy=eddy))


def modal_wall_step(*, mesh, modes, previous, mass, stiffness, damping, displacement, speed, drive, dt, viscosity, density, outlet="x_max", boundary_velocity=0) -> dict[str, object]:
    """Advance a coupled modal structure and a deforming fluid mesh.

    Parameters
    ----------
    mesh, modes, previous
        Reference mesh (m), dimensionless displacement extensions (modes,nodes,3)
        and previous physical flow velocity (nodes,3) in m/s.
    mass, stiffness, damping
        Symmetric generalized matrices in kg, N/m and N s/m.
    displacement, speed, drive
        Generalized coordinates (m), speeds (m/s) and forces (N).
    dt, viscosity, density, outlet, boundary_velocity
        ALE flow inputs in SI. The outlet must remain fixed.

    Returns
    -------
    dict
        Updated mesh, flow, coordinates, velocities, projected fluid forces
        and relative force imbalance. Uses fixed linear structural modes.
    """
    previous = _magnitude(previous, "m/s")
    dt = _magnitude(dt, "s")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    mass = _magnitude(mass, "kg")
    stiffness = _magnitude(stiffness, "N/m")
    damping = _magnitude(damping, "N*s/m")
    displacement = _magnitude(displacement, "m")
    speed = _magnitude(speed, "m/s")
    drive = _magnitude(drive, "N")
    boundary_velocity = _magnitude(boundary_velocity, "m/s")
    shapes = _real(values=modes, name="wall modes")
    if shapes.ndim != 3 or shapes.shape[1:] != mesh.points.shape or mesh.points.shape[1] != 3 or not len(shapes) or not 0 < dt < np.inf:
        raise ValueError("Use 3D mode extensions and a positive time step.")
    count = len(shapes)
    boundary = np.unique(mesh.boundary_facets)
    fixed = mesh.boundary_facets[mesh.face_indices(name=outlet)]
    if not len(fixed) or np.any(shapes[:, fixed]) or np.linalg.matrix_rank(shapes[:, boundary].reshape(count, -1)) != count:
        raise ValueError("Keep the outlet fixed and use independent wall modes.")
    m, k, c = [_real(values=v, name="modal matrix") for v in (mass, stiffness, damping)]
    for i, mat in enumerate((m, k, c)):
        if mat.shape != (count, count) or not np.allclose(mat, mat.T) or np.linalg.eigvalsh(mat).min() < 0 or (i == 0 and np.linalg.eigvalsh(mat).min() == 0):
            raise ValueError("Check symmetric modal matrices and positive mass.")
    q, v, external = [_real(values=a, name="modal vector") for a in (displacement, speed, drive)]
    if any(a.shape != (count,) for a in (q, v, external)):
        raise ValueError("Provide one entry per mode.")
    old = mesh.points + np.einsum("m,mij->ij", q, shapes)
    impedance = m / dt + c + dt * k
    load = m @ v / dt + external - k @ q
    inverse = np.linalg.inv(impedance)
    trial = v.copy()
    prior = None
    for _ in range(50):
        motion = np.einsum("m,mij->ij", trial, shapes)
        current = FunctionSpace(points=old + dt * motion, cells=mesh.cells)
        flow = laminar_flow(mesh=current, previous_points=old, previous=previous, dt=dt, viscosity=viscosity, density=density, boundary_velocity=boundary_velocity + motion[boundary], outlet=outlet, closure=FlowClosure(model="newtonian"))
        feedback = -np.einsum("mij,ij->m", shapes[:, boundary], flow.reactions[boundary])
        defect = impedance @ trial - load - feedback
        error = np.linalg.norm(defect) / max(np.linalg.norm(load), np.linalg.norm(feedback), 1e-20)
        if error < 1e-6:
            return dict(mesh=current, flow=flow, displacement=q + dt * trial, speed=trial, force=feedback, residual=error)
        if prior is not None:
            delta = defect - prior[1]
            if delta @ delta > 0:
                inverse += np.outer(trial - prior[0] - inverse @ delta, delta) / (delta @ delta)
        prior = trial, defect
        trial = trial - inverse @ defect
    raise ConvergenceError("Modal wall solve failed to converge.")
