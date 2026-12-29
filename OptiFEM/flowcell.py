"""Microfluidic channels and passive tracers in SI units."""

import numpy as np
from .continuum import laminar_flow
from .core.arrays import _magnitude, _real
from .forms import AffineElements
from .coupling import _locate
from .space import FunctionSpace
from .mixed import ConstrainedSystem
from ._native import ConvergenceError


def trace_particles(*, mesh, velocity, seeds, duration, steps, diameter=None, viscosity=1e-3, particle_density=1000.0, fluid_density=1000.0, gravity=None, temperature=None, seed=0, force=None, initial_velocity=None, release=0, force_density=None) -> dict[str, object]:
    """Integrate dilute point tracers on a linear simplex mesh by midpoint steps.

    Parameters
    ----------
    mesh : FunctionSpace
        Fluid triangles or tetrahedra in metres. Holes represent impermeable obstacles.
    velocity : array_like
        Nodal velocity in m/s (nodes, dimension), or uniformly sampled frames
        (frames, nodes, dimension) spanning the duration including both endpoints.
    seeds : array_like
        Initial positions (particles, dimension) in metres.
    duration : float
        Elapsed time in seconds.
    steps : int
        Number of integration intervals. Refine until transit times stabilize.
    diameter, particle_density : float or array_like, optional
        Particle diameter in m and density in kg/m³, scalar or per particle.
        Omit diameter for ideal tracers. Diameter sets drag, not wall clearance.
    viscosity, fluid_density : float
        Dynamic viscosity in Pa s and fluid density in kg/m³.
    gravity : array_like, optional
        Acceleration (dimension,) in m/s². Includes displaced-fluid buoyancy.
    temperature, seed : float and int, optional
        Temperature in K enables overdamped Stokes-Einstein diffusion.
        Use steps long compared with the drag relaxation time.
    force : callable, optional
        Called with time in seconds, positions in m and particle indices
        as keyword arguments time, positions and indices. Return external
        force in N, broadcastable to (active particles, dimension).
    force_density : array_like, optional
        Force per particle volume (cells, dimension), in N/m³.
    initial_velocity : array_like, optional
        Velocity at release in m/s, defaulting to the local fluid velocity.
    release : int or array_like
        Integration step of release for each seed. Earlier positions stay
        at the seed and are excluded from instrument readings.

    Returns
    -------
    dict
        Positions (steps+1, particles, dimension) in metres and times in seconds.
        Paths stop at the first exterior edge. A stop time of infinity
        indicates a tracer still in the fluid. The wall absorbs particle centers. Coupling is one-way.
    """
    velocity = _magnitude(velocity, "m/s")
    seeds = _magnitude(seeds, "m")
    duration = _magnitude(duration, "s")
    diameter = _magnitude(diameter, "m")
    viscosity = _magnitude(viscosity, "Pa*s")
    particle_density = _magnitude(particle_density, "kg/m**3")
    fluid_density = _magnitude(fluid_density, "kg/m**3")
    gravity = _magnitude(gravity, "m/s**2")
    temperature = _magnitude(temperature, "K")
    initial_velocity = _magnitude(initial_velocity, "m/s")
    force_density = _magnitude(force_density, "N/m**3")
    cells = mesh.cells
    points = mesh.points
    field = _real(values=velocity, name="velocity")
    starts = _real(values=seeds, name="seeds")
    dim = points.shape[1]
    width = dim + 1
    if dim not in (2, 3) or cells.shape[1] != width or starts.ndim != 2 or starts.shape[1] != dim or not len(starts):
        raise ValueError("Match seeds to linear triangles or tetrahedra")
    if type(steps) is not int or steps < 1 or not 0 < duration < np.inf:
        raise ValueError("Use positive duration and step count")
    if field.ndim == 2:
        field = field[None]
    if field.ndim != 3 or field.shape[1:] != points.shape or not len(field):
        raise ValueError("Check velocity frames and nodes")
    gradients = AffineElements(space=mesh).gradients
    origin = points[cells[:, 0]]
    neighbors = np.full_like(cells, -1, dtype=int)
    edges = np.sort(cells[:, np.where(~np.eye(width, dtype=bool))[1].reshape(width, dim)].reshape(-1, dim), axis=1)
    order = np.lexsort(edges.T)
    shared = np.flatnonzero((edges[order[:-1]] == edges[order[1:]]).all(1))
    first, second = order[shared], order[shared + 1]
    neighbors.flat[first] = second // width
    neighbors.flat[second] = first // width
    base = np.eye(width)[0]
    indices, _ = _locate(source=mesh, points=starts)
    releases = np.broadcast_to(np.asarray(release), (len(starts),))
    if releases.dtype.kind not in "iu" or np.any(releases < 0) or np.any(releases >= steps):
        raise ValueError("Choose integer release steps inside the observation window")
    dt = duration / steps
    if diameter is None and any(v is not None for v in (gravity, temperature, force, initial_velocity, force_density)):
        raise ValueError("Set particle diameter to use drag, external forces or diffusion")
    if diameter is not None:
        sizes = np.broadcast_to(_real(values=diameter, name="diameter"), (len(starts),))
        densities = np.broadcast_to(_real(values=particle_density, name="particle density"), sizes.shape)
        if np.any(sizes <= 0) or np.any(densities <= 0) or not 0 < viscosity < np.inf or not 0 < fluid_density < np.inf:
            raise ValueError("Use positive diameters, densities and viscosity")
        if force_density is not None:
            force_density = _real(values=force_density, name="force density")
            if force_density.shape != (len(mesh.cells), starts.shape[1]):
                raise ValueError("Match force vectors to mesh cells.")
        drag = 3 * np.pi * viscosity * sizes
        volume = np.pi * sizes**3 / 6
        tau = densities * volume / drag
        relaxation = -np.expm1(-dt / tau)
        settling = np.zeros_like(starts)
        if gravity is not None:
            settling[:] = ((densities - fluid_density) * volume / drag)[:, None] * _real(values=gravity, name="gravity")
        velocities = np.zeros_like(starts)
        if initial_velocity is not None:
            velocities[:] = _real(values=initial_velocity, name="initial velocity")
        if temperature is not None:
            if not 0 < temperature < np.inf or dt < 10 * tau.max():
                raise ValueError("Brownian steps require positive temperature and at least ten drag relaxation times")
            generator = np.random.default_rng(seed)
            sigma = np.sqrt(2 * 1.380649e-23 * temperature * dt / drag)

    def walk(*, start, target, triangles):
        """Walk the actual segment across adjacent faces, stopping at holes."""
        current = triangles.copy()
        fraction = np.ones(len(current))
        pending = np.arange(len(current))
        for _ in range(len(cells) + 1):
            ids = current[pending]
            end = base + np.einsum("ijk,ik->ij", gradients[ids], target[pending] - origin[ids])
            outside = end.min(1) < -1e-10
            if not outside.any():
                return current, fraction
            pending = pending[outside]
            ids = ids[outside]
            end = end[outside]
            begin = base + np.einsum("ijk,ik->ij", gradients[ids], start[pending] - origin[ids])
            # Edges crossed before entering this triangle must be ignored.
            ratios = np.full_like(begin, np.inf)
            np.divide(begin, begin - end, out=ratios, where=(end < -1e-10) & (begin - end > 0))
            face = ratios.argmin(1)
            adjacent = neighbors[ids, face]
            exit_mask = adjacent < 0
            fraction[pending[exit_mask]] = np.clip(ratios.min(1)[exit_mask], 0, 1)
            pending = pending[~exit_mask]
            current[pending] = adjacent[~exit_mask]
        raise ValueError("Particle walk failed. Reduce the step size.")

    def sample(*, positions, triangles, step):
        """Interpolate in space and time."""
        weights = base + np.einsum("ijk,ik->ij", gradients[triangles], positions - origin[triangles])
        frame = step * (len(field) - 1) / steps
        left = int(frame)
        nodes = cells[triangles]
        values = field[left, nodes]
        if len(field) > 1:
            values = values + (frame - left) * (field[left + 1, nodes] - values)
        return np.einsum("ij,ijk->ik", weights, values)

    positions = np.empty((steps + 1, *starts.shape))
    positions[0] = starts
    stop = np.full(len(starts), np.inf)
    for n in range(steps):
        active = np.flatnonzero(np.isinf(stop) & (releases <= n))
        positions[n + 1] = positions[n]
        if not len(active):
            if np.isfinite(stop).all():
                positions[n + 1 :] = positions[n]
                break
            continue
        start = positions[n, active]
        ids = indices[active]
        flow = sample(positions=start, triangles=ids, step=n)
        half = 0.5 * dt * flow
        middle, part = walk(start=start, target=start + half, triangles=ids)
        travel = dt * sample(positions=start + half * part[:, None], triangles=middle, step=n + 0.5)
        travel[part < 1] = 2 * half[part < 1]
        if diameter is not None:
            if initial_velocity is None:
                new = releases[active] == n
                velocities[active[new]] = flow[new]
            equilibrium = travel / dt + settling[active]
            if force_density is not None:
                equilibrium += force_density[ids] * (volume[active] / drag[active])[:, None]
            if force is not None:
                applied = force(time=n * dt, positions=start, indices=active)
                equilibrium += _real(values=_magnitude(applied, "N"), name="particle force") / drag[active, None]
            # Exact drag response for the frozen midpoint fluid sample.
            change = (equilibrium - velocities[active]) * relaxation[active, None]
            travel = dt * equilibrium - tau[active, None] * change
            velocities[active] += change
            if temperature is not None:
                travel += sigma[active, None] * generator.standard_normal(travel.shape)
        indices[active], fraction = walk(start=start, target=start + travel, triangles=ids)
        positions[n + 1, active] = start + travel * fraction[:, None]
        stop[active[fraction < 1]] = (n + fraction[fraction < 1]) * dt
    return dict(positions=positions, time=np.linspace(0, duration, steps + 1), stop=stop, release=releases.copy())


def extrude_channel(*, section, depth, layers=4, grading=1.0) -> FunctionSpace:
    """Sweep a linear fluid section into a conforming tetrahedral channel.

    Parameters
    ----------
    section : FunctionSpace
        Triangular cross section in the xy plane in metres.
    depth : float
        Positive depth along z in metres, centered at zero.
    layers : int
        Even number of intervals. The middle plane matches section node order.
    grading : float
        Exponent from one to three. Larger exponents cluster planes near walls.

    Returns
    -------
    FunctionSpace
        Three tetrahedra per triangle per interval. Holes stay open
        through the full depth. Node indices are layer-major.
    """
    depth = _magnitude(depth, "m")
    if section.points.shape[1] != 2 or section.cells.shape[1] != 3 or type(layers) is not int or layers < 2 or layers % 2 or not 1 <= grading <= 3 or not 0 < depth < np.inf:
        raise ValueError("Check section, depth, even layer count and wall grading")
    count = len(section.points)
    normalized = np.linspace(-1, 1, layers + 1)
    z = np.sign(normalized) * depth * 0.5 * (1 - (1 - abs(normalized)) ** grading)
    points = np.column_stack((np.tile(section.points, (layers + 1, 1)), np.repeat(z, count)))
    # Global vertex ordering ensures the same diagonal on shared
    # quadrilateral faces even if neighboring triangles have opposite order.
    a, b, c = np.sort(section.cells, axis=1).T
    one = np.vstack([np.column_stack(group) for group in ((a, b, c, c + count), (a, b, b + count, c + count), (a, a + count, b + count, c + count))])
    cells = (one[None] + np.arange(layers)[:, None, None] * count).reshape(-1, 4)
    vertices = points[cells]
    flip = np.linalg.det(vertices[:, 1:] - vertices[:, :1]) < 0
    cells[flip, :2] = cells[flip, 1::-1]
    return FunctionSpace(points=points, cells=cells)


def turbulent_channel(*, mesh, friction_reynolds, viscosity, density, model="cess", intervals=160, wall_flux=None, heat_capacity=4180.0, conductivity=0.6, turbulent_prandtl=0.85, inlet_bulk=293.15) -> dict[str, object]:
    """Solve the fully developed plane-channel mean momentum balance.

    Parameters
    ----------
    wall_flux : float, optional
        Equal inward heat flux on both walls in W/m². Enables a thermally
        developed passive scalar with no axial diffusion or viscous heating.
    heat_capacity, conductivity : float
        Specific heat in J/(kg K) and thermal conductivity in W/(m K).
    turbulent_prandtl, inlet_bulk : float
        Eddy Prandtl number and inlet mixing-cup temperature in kelvin.
    model : str
        "cess" or "sst". SST solves the steady Menter SST-2003m transport
        equations across the half-gap in wall units, without inlet development.
    intervals : int
        Number of wall-normal SST intervals, independent of display resolution.
    mesh : FunctionSpace
        Linear triangular mesh of an unobstructed xy rectangle in metres.
    friction_reynolds : float
        Friction Reynolds number based on half-height and friction speed,
        between 180 and 5200. The flow is assumed turbulent.
    viscosity, density : float
        Molecular dynamic viscosity in Pa s and fluid density in kg/m³.

    Returns
    -------
    dict
        One steady velocity frame (1, nodes, 2) in m/s, pressure (1, nodes)
        in Pa relative to the outlet, nodal eddy viscosity ratio, pressure
        drop (Pa), bulk speed (m/s), wall shear magnitude (Pa) and relative
        boundary flux imbalance. SST also reports nodal kinetic energy
        (m²/s²) and specific dissipation rate (1/s). Both smooth-wall models
        omit instantaneous fluctuations and particle dispersion.

    Notes
    -----
    Integrate the linear total shear from the nearest wall to the center.
    The Cess closure uses equation 3.1 of "Optimisation and modelling of eddy
    viscosity in the resolvent analysis of turbulent channel flows", JFM.
    """
    friction_reynolds = _magnitude(friction_reynolds, "dimensionless")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    wall_flux = _magnitude(wall_flux, "W/m**2")
    heat_capacity = _magnitude(heat_capacity, "J/(kg*K)")
    conductivity = _magnitude(conductivity, "W/(m*K)")
    inlet_bulk = _magnitude(inlet_bulk, "K")
    if not 180 <= friction_reynolds <= 5200 or not 0 < viscosity < np.inf or not 0 < density < np.inf:
        raise ValueError("Use friction Reynolds number 180–5200 and positive fluid properties")
    if mesh.points.shape[1] != 2 or mesh.cells.shape[1] != 3:
        raise ValueError("Use a planar channel with linear triangles")
    x, y = mesh.points.T
    height = np.ptp(y)
    length = np.ptp(x)
    boundary = mesh.points[mesh.boundary_facets]
    on_edge = np.any(np.all(boundary == mesh.points.min(0), axis=1) | np.all(boundary == mesh.points.max(0), axis=1), axis=1)
    if not on_edge.all() or not np.isclose(mesh.measures.sum(), length * height, rtol=1e-10, atol=0):
        raise ValueError("The turbulent model requires a straight, unobstructed channel")
    half = height / 2
    friction_speed = friction_reynolds * viscosity / (density * half)
    shear = density * friction_speed**2
    # Integrate in wall units, resolving the viscous sublayer independently of the display grid.
    diagnostics = {}
    if model == "cess":
        eta = np.linspace(0, 1, int(np.ceil(16 * friction_reynolds)) + 1)
        radius = 1 - eta
        damping = -np.expm1(-friction_reynolds * eta / 25.4)
        mixing = (0.426 * friction_reynolds / 3) * (1 - radius**2) * (1 + 2 * radius**2) * damping
        ratio = (np.hypot(1, mixing) - 1) / 2
        slope = friction_speed * friction_reynolds * radius / (1 + ratio)
        profile = np.r_[0, np.cumsum((slope[:-1] + slope[1:]) * 0.5 / (len(eta) - 1))]
        bulk = np.mean((profile[:-1] + profile[1:]) * 0.5)
    elif model == "sst":
        wall, ratio, energy, omega = _sst_profile(reynolds=friction_reynolds, intervals=intervals)
        eta = wall / friction_reynolds
        slope = (1 - eta) / (1 + ratio)
        profile = friction_speed * np.r_[0, np.cumsum((slope[:-1] + slope[1:]) * 0.5 * np.diff(wall))]
        bulk = np.sum((profile[:-1] + profile[1:]) * 0.5 * np.diff(eta))
        ordinate = np.minimum(y - y.min(), y.max() - y) / half
        diagnostics = dict(turbulent_energy=np.interp(ordinate, eta, energy) * friction_speed**2, specific_dissipation=np.interp(ordinate, eta, omega) * friction_speed**2 * density / viscosity)
    else:
        raise ValueError("Choose cess or sst.")
    distance = np.minimum(y - y.min(), y.max() - y) / half
    speed = np.interp(distance, eta, profile)
    diagnostics.update(wall_units=friction_reynolds * distance, reynolds_shear=shear * (1 - distance) * np.interp(distance, eta, ratio / (1 + ratio)), friction_factor=8 * (friction_speed / bulk) ** 2)
    if wall_flux is not None:
        if not np.isfinite(wall_flux) or not all(0 < v < np.inf for v in (heat_capacity, conductivity, turbulent_prandtl, inlet_bulk)):
            raise ValueError("Check heat flux, temperature, conductivity, heat capacity and turbulent Prandtl number")
        # From wall to centre, integrated advection reduces heat flux
        # from q to zero. Normalize the offset by the mixing-cup mean.
        widths = np.diff(eta)
        fraction = 1 - np.r_[0, np.cumsum((profile[1:] + profile[:-1]) * widths / (2 * bulk))]
        effective = conductivity + viscosity * heat_capacity * ratio / turbulent_prandtl
        gradient = half * fraction / effective
        resistance = np.r_[0, np.cumsum((gradient[1:] + gradient[:-1]) * widths / 2)]
        weighted = profile * resistance
        mean = np.sum((weighted[1:] + weighted[:-1]) * widths) / (2 * bulk)
        rise = wall_flux * length / (half * density * heat_capacity * bulk)
        offset = wall_flux * (mean - resistance)
        if inlet_bulk + min(0, rise) + offset.min() <= 0 or not np.isfinite(rise + offset.max()):
            raise ValueError("Check wall flux and inlet temperature for nonphysical temperatures")
        temperature = inlet_bulk + rise * (x - x.min()) / length + np.interp(distance, eta, offset)
        diagnostics.update(temperature=temperature, outlet_bulk=inlet_bulk + rise, outlet_wall=inlet_bulk + rise + wall_flux * mean, nusselt=4 * half / (conductivity * mean), heat_flux=wall_flux * np.interp(distance, eta, fraction))
    pressure = shear * (x.max() - x) / half
    fluxes = []
    for side in ("x_min", "x_max"):
        ids = mesh.face_indices(name=side)
        fluxes.append(mesh.boundary_measures[ids] @ speed[mesh.boundary_facets[ids]].mean(1))
    if min(fluxes) <= 0:
        raise ValueError("Resolve the channel interior on both ends")
    return dict(**diagnostics, velocity=np.column_stack((speed, np.zeros_like(speed)))[None], pressure=pressure[None], eddy_ratio=np.interp(distance, eta, ratio), drop=shear * length / half, bulk=bulk, shear=shear, imbalance=abs(1 - fluxes[1] / fluxes[0]))


def flow_cell(*, mesh, speed, viscosity, density, steps=0, duration=None, wall_temperature=None, inlet_temperature=293.15, diffusivity=1.43e-7, mixing=False, progress=None, closure=None) -> dict[str, object]:
    """Solve a planar or rectangular 3D channel with a parabolic left inlet and free right outlet.

    Parameters
    ----------
    mesh : FunctionSpace
        Connected triangular or tetrahedral fluid domain in metres with unobstructed ends.
    speed, viscosity, density : float
        Peak inlet speed (m/s), dynamic viscosity (Pa s), density (kg/m³).
    steps, duration : int, float
        Zero steps selects steady flow. Otherwise ramp from rest over
        the first half of duration in seconds using backward Euler.
    wall_temperature, inlet_temperature : float, optional
        Fixed wall and incoming temperatures in K for passive heat transport.
    diffusivity : float
        Thermal or solute diffusivity in m²/s.
    mixing : bool
        Transport a unit concentration entering in the upper half.
    closure : FlowClosure, optional
        Shear or eddy viscosity model. Smagorinsky requires transient 3D flow.
    progress : callable, optional
        Receives completed step number.

    Returns
    -------
    dict
        Final FlowResult, nodal pressure (Pa) and velocity frames (m/s), optional transported
        scalar frames (K or fraction), pressure drop (Pa) and relative flux defect.
        Constant fluid properties. No feedback from the scalar to momentum.
    """
    speed = _magnitude(speed, "m/s")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    duration = _magnitude(duration, "s")
    wall_temperature = _magnitude(wall_temperature, "K")
    inlet_temperature = _magnitude(inlet_temperature, "K")
    diffusivity = _magnitude(diffusivity, "m**2/s")
    dim = mesh.points.shape[1]
    if dim not in (2, 3) or mesh.cells.shape[1] != dim + 1:
        raise ValueError("Provide linear fluid elements")
    x, y = mesh.points.T[:2]
    area = np.prod(np.ptp(mesh.points[:, 1:], axis=0))
    if not 0 < speed < np.inf or type(steps) is not int or steps < 0 or (steps and (duration is None or not 0 < duration < np.inf)):
        raise ValueError("Check speed, duration and steps")
    if mixing and wall_temperature is not None:
        raise ValueError("Choose dye or heat transport")
    boundary = np.unique(mesh.boundary_facets)
    inlet = boundary[x[boundary] == x.min()]
    outlet = boundary[x[boundary] == x.max()]
    if min(len(inlet), len(outlet)) < 3 or any(not np.isclose(mesh.boundary_measures[mesh.face_indices(name=name)].sum(), area, rtol=1e-8, atol=0) for name in ("x_min", "x_max")):
        raise ValueError("Resolve the inlet and outlet")
    eta = (y[inlet] - y.min()) / np.ptp(y)
    profile = np.zeros_like(mesh.points)
    profile[inlet, 0] = 4 * speed * eta * (1 - eta)
    if dim == 3:
        z = mesh.points[:, 2]
        depth = (z[inlet] - z.min()) / np.ptp(z)
        profile[inlet, 0] *= 4 * depth * (1 - depth)
    if not np.any(profile):
        raise ValueError("Resolve the inlet interior")
    previous = np.zeros_like(profile) if steps else None
    frames = [previous] if steps else []
    pressure_frames = [np.zeros(len(x))] if steps else []
    scalar = []
    dt = duration / steps if steps else None
    if mixing or wall_temperature is not None:
        if not 0 < diffusivity < np.inf or not 0 < inlet_temperature < np.inf or (not mixing and not 0 < wall_temperature < np.inf):
            raise ValueError("Use positive diffusivity and absolute temperatures")
        forms = AffineElements(space=mesh)
        fixed = inlet if mixing else np.setdiff1d(boundary, outlet)
        values = (y[inlet] > (y.min() + y.max()) / 2).astype(float) if mixing else np.where(x[fixed] == x.min(), inlet_temperature, wall_temperature)
        if steps:
            scalar.append(np.full(len(x), 0.0 if mixing else inlet_temperature))
    for n in range(1, max(steps, 1) + 1):
        flow = laminar_flow(mesh=mesh, viscosity=viscosity, density=density, boundary_velocity=profile[boundary] * min(1, 2 * n / max(steps, 1)), outlet="x_max", previous=previous, dt=dt, closure=closure)
        frames.append(flow.velocity)
        pressure_frames.append(flow.pressure)
        if steps:
            previous = flow.velocity
        if mixing or wall_temperature is not None:
            drift = flow.velocity[mesh.cells].mean(1)
            length = (2 * mesh.measures) ** 0.5 if dim == 2 else np.cbrt(6 * mesh.measures)
            tau = 1 / np.hypot(2 * np.linalg.norm(drift, axis=1) / length, 4 * diffusivity / length**2)
            tensor = diffusivity * np.eye(dim) + tau[:, None, None] * drift[:, :, None] * drift[:, None, :]
            matrix = forms.tensor_stiffness(tensor=tensor) + forms.advection(velocity=drift)
            rhs = np.zeros_like(x)
            if steps:
                mass = mesh.mass() * (1 / dt)
                matrix = matrix + mass
                rhs = mass @ scalar[-1]
            scalar.append(ConstrainedSystem(matrix=matrix, dofs=fixed, values=values).solve(rhs=rhs).values)
        if progress:
            progress(n)
    flux = []
    pressure = []
    for name in ("x_min", "x_max"):
        ids = mesh.face_indices(name=name)
        facets = mesh.boundary_facets[ids]
        for array, results in ((flow.velocity[:, 0], flux), (flow.pressure, pressure)):
            results.append(mesh.boundary_measures[ids] @ array[facets].mean(axis=1))
    return dict(flow=flow, pressure=np.array(pressure_frames), velocity=np.array(frames), scalar=np.array(scalar), drop=(pressure[0] - pressure[1]) / area, imbalance=abs(1 - flux[1] / flux[0]))


def focused_flow(*, mesh, sample_rate, sheath_rates, viscosity=1e-3, density=1000, ports=(0.125, 0.375), **options) -> dict[str, object]:
    """Solve steady incompressible flow with opposed sheath inlets.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear triangular or tetrahedral fluid domain in metres with
        rectangular ends, flat side ports and an open positive x outlet.
    sample_rate : float
        Positive sample flow at x_min in m³/s (m²/s in 2D).
    sheath_rates : pair of floats
        Nonnegative inward rates at y_min and y_max in the same units.
    viscosity, density : float
        Dynamic viscosity in Pa s and fluid density in kg/m³.
    ports : pair of floats
        Start and end of both side ports as fractions of channel length.
        Align the endpoints with mesh planes for a sharp port boundary.
    **options
        Further laminar_flow controls, for example tolerance or force.

    Returns
    -------
    dict
        FlowResult, outlet and input volume rates, relative flux defect,
        average end pressures and nodal imposed velocity. Each inlet uses
        a product of parabolas normalized by the actual facet quadrature.
    """
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    points = mesh.points
    dim = points.shape[1]
    if dim not in (2, 3) or mesh.cells.shape[1] != dim + 1:
        raise ValueError("Use linear triangles or tetrahedra")
    rate_unit = "m**3/s" if mesh.points.shape[1] == 3 else "m**2/s"
    sample_rate = _magnitude(sample_rate, rate_unit)
    sheath_rates = _magnitude(sheath_rates, rate_unit)
    rates = _real(values=[sample_rate, *sheath_rates], name="rates")
    if rates.shape != (3,) or rates[0] <= 0 or np.any(rates < 0) or not 0 < ports[0] < ports[1] < 1:
        raise ValueError("Check sample and sheath rates and port extent")
    normalized = (points - points.min(0)) / np.ptp(points, axis=0)
    boundary = np.unique(mesh.boundary_facets)
    prescribed = np.zeros_like(points)
    weights = {}
    for name in ("x_min", "y_min", "y_max", "x_max"):
        ids = mesh.face_indices(name=name)
        facets = mesh.boundary_facets[ids]
        weights[name] = np.bincount(facets.ravel(), weights=np.repeat(mesh.boundary_measures[ids] / dim, dim), minlength=len(points))
        if not weights[name].sum():
            raise ValueError("Missing channel face")
    for name, axis, sign, rate in zip(("x_min", "y_min", "y_max"), (0, 1, 1), (1, 1, -1), rates):
        if not rate:
            continue
        u = normalized[:, 1] if axis == 0 else np.clip((normalized[:, 0] - ports[0]) / (ports[1] - ports[0]), 0, 1)
        shape = u * (1 - u)
        if dim == 3:
            z = normalized[:, 2]
            shape *= z * (1 - z)
        shape[weights[name] == 0] = 0
        integral = weights[name] @ shape
        if integral <= 0:
            raise ValueError("Refine each inlet to resolve the profile")
        prescribed[:, axis] += sign * rate * shape / integral
    solution = laminar_flow(mesh=mesh, viscosity=viscosity, density=density, boundary_velocity=prescribed[boundary], outlet="x_max", **options)
    outlet = weights["x_max"] @ solution.velocity[:, 0]
    pressures = [weights[name] @ solution.pressure / weights[name].sum() for name in ("x_min", "x_max")]
    return dict(flow=solution, rates=rates, outlet=outlet, imbalance=abs(1 - outlet / rates.sum()), pressures=pressures, prescribed=prescribed)


def crossing_events(*, paths, plane, axis=0) -> dict[str, object]:
    """Measure first positive crossings of a virtual plane.

    Parameters
    ----------
    paths : dict
        Output of trace_particles with positions in m and time in s.
    plane : float
        Detector coordinate in m.
    axis : int
        Normal axis, indexed from zero.

    Returns
    -------
    dict
        Particle indices, interpolated arrival times (s), positions (m)
        and segment velocities (m/s), sorted by arrival.
    """
    plane = _magnitude(plane, "m")
    xyz = paths["positions"]
    if not np.isfinite(plane) or not 0 <= axis < xyz.shape[-1]:
        raise ValueError("Invalid detector plane")
    distance = xyz[:, :, axis] - plane
    hits = (distance[:-1] < 0) & (distance[1:] >= 0)
    particles = np.flatnonzero(hits.any(0))
    i = hits[:, particles].argmax(0)
    start = xyz[i, particles]
    jump = xyz[i + 1, particles] - start
    times = paths["time"]
    dt = np.minimum(times[i + 1], paths["stop"][particles]) - times[i]
    fraction = -distance[i, particles] / jump[:, axis]
    time = times[i] + fraction * dt
    order = np.argsort(time, kind="stable")
    return dict(particle=particles[order], time=time[order], position=(start + fraction[:, None] * jump)[order], velocity=(jump / dt[:, None])[order])


def _sst_profile(*, reynolds, intervals):
    """Solve fully developed SST-2003m with symmetry at the centerline.

    Wall units remove density and viscosity. Use the exact shear balance
    to update the mean shear at each Picard iteration. See the Turbulence
    Modeling Resource, https://tmbwg.github.io/turbmodels/sst.html.
    """
    if type(intervals) is not int or not 48 <= intervals <= 1024:
        raise ValueError("Choose 48–1024 wall-normal intervals.")
    y = np.expm1(np.linspace(0, np.log1p(reynolds), intervals + 1))
    spacing = np.diff(y)
    width = 0.5 * (spacing + np.r_[spacing[1:], 0])
    distance = y[1:]
    energy = 3 * (1 - np.exp(-y / 12)) ** 2
    omega = 1 / (0.123 * (y + 0.01)) + 80 / (y + 0.01) ** 2
    omega[0] = 60 / (0.075 * spacing[0] ** 2)
    shear = (1 - y / reynolds) / (1 + energy / omega)

    def transport(*, diffusion, source, sink, wall_value):
        conductance = (diffusion[:-1] + diffusion[1:]) / (2 * spacing)
        diagonal = conductance + np.r_[conductance[1:], 0] + sink * width
        rhs = source * width
        rhs[0] += conductance[0] * wall_value
        for i in range(1, intervals):
            factor = conductance[i] / diagonal[i - 1]
            diagonal[i] -= factor * conductance[i]
            rhs[i] += factor * rhs[i - 1]
        answer = np.empty_like(y)
        answer[0] = wall_value
        answer[-1] = rhs[-1] / diagonal[-1]
        for i in range(intervals - 1, 0, -1):
            answer[i] = (rhs[i - 1] + conductance[i] * answer[i + 1]) / diagonal[i - 1]
        return answer

    for _ in range(2500):
        k, w = energy[1:], omega[1:]
        cross = 2 * 0.856 * np.gradient(energy, y)[1:] * np.gradient(omega, y)[1:] / w
        cross[-1] = 0
        viscous = 500 / (distance**2 * w)
        turbulent = np.sqrt(k) / (0.09 * w * distance)
        blend = np.tanh(np.minimum(np.maximum(turbulent, viscous), 4 * 0.856 * k / (np.maximum(cross, 1e-10) * distance**2)) ** 4)
        limiter = np.tanh(np.maximum(2 * turbulent, viscous) ** 2)
        ratio = np.r_[0, 0.31 * k / np.maximum(0.31 * w, abs(shear[1:]) * limiter)]
        shear = (1 - y / reynolds) / (1 + ratio)
        production = np.minimum(ratio[1:] * shear[1:] ** 2, 0.9 * k * w)
        cross *= 1 - blend
        next_k = transport(diffusion=1 + ratio * np.r_[0.85, 1 - 0.15 * blend], source=production, sink=0.09 * w, wall_value=0)
        next_w = transport(diffusion=1 + ratio * np.r_[0.5, 0.856 - 0.356 * blend], source=(0.44 + (5 / 9 - 0.44) * blend) * production / ratio[1:] + np.maximum(cross, 0), sink=(0.0828 - 0.0078 * blend) * w - np.minimum(cross, 0) / w, wall_value=omega[0])
        residual = max(np.max(abs(next_k[1:] / k - 1)), np.max(abs(next_w[1:] / w - 1)))
        if residual < 1e-7:
            return y, ratio, energy, omega
        energy += 0.35 * (next_k - energy)
        omega += 0.35 * (next_w - omega)
    raise ConvergenceError("The SST channel transport equations did not converge.")
