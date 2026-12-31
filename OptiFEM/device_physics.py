"""Boundary-driven tetrahedral flow and finite-load tests in SI units."""

import numpy as np
from .core.arrays import _magnitude

from .continuum import FlowClosure, laminar_flow
from .mechanics import ElasticSolid


def plane_load(mesh, face):
    """Return outward Cartesian normal and consistent boundary weights in m²."""
    if mesh.points.shape[1] != 3 or face not in [a + s for a in "xyz" for s in ("_min", "_max")]:
        raise ValueError("Choose a bounding plane on a tetrahedral mesh.")
    normal = np.eye(3)["xyz".index(face[0])] * (1 if face.endswith("max") else -1)
    mask = np.zeros(len(mesh.boundary_facets))
    mask[mesh.face_indices(name=face)] = 1
    weights = mesh.integral_weights(boundary=True, coefficient=mask)
    if weights.sum() <= 0:
        raise ValueError("The chosen plane has no exterior faces.")
    return normal, weights


def flow_volume(*, mesh, inlet, outlet, speed, density, viscosity, model="newtonian", scale=0, duration=0, steps=1, drag=0, progress=None, time_tolerance=None, accepted=None):
    """Drive a no-slip volume with a tapered normal inlet or a tangential lid.

    Speed (m/s) is the centreline value of a biquadratic face profile.
    A closed cavity (outlet=None) uses the next Cartesian axis as lid direction.
    The outlet is a natural traction boundary. Drag is volumetric in Pa s/m².
    Nonzero duration (s) starts from rest. If time_tolerance is given,
    use step doubling to control the local RMS velocity defect relative
    to the drive speed. The initial proposed step is duration / steps.
    accepted(time, defect, solution) is called only on accepted steps.
    For SST, scale is the inlet turbulence intensity fraction. The box
    uses a mixing length of 7% of the smallest span, wall omega from
    first-node spacing and lagged viscosity. Use fixed transient steps.
    Returns final fields and inlet/outlet integrated volume rates in m³/s.
    """
    speed = _magnitude(speed, "m/s")
    density = _magnitude(density, "kg/m**3")
    viscosity = _magnitude(viscosity, "Pa*s")
    duration = _magnitude(duration, "s")
    drag = _magnitude(drag, "Pa*s/m**2")
    if inlet == outlet or not 0 < speed < np.inf or not 0 <= duration < np.inf or type(steps) is not int or steps < 1:
        raise ValueError("Check speed, duration, steps and distinct inlet and outlet.")
    if model not in ("newtonian", "mixing_length", "wale", "smagorinsky", "sst") or (not duration and steps != 1):
        raise ValueError("Choose a supported closure and a single step for steady flow.")
    normal, area = plane_load(mesh, inlet)
    if outlet is not None:
        exit_normal, exit_area = plane_load(mesh, outlet)
    boundary = np.unique(mesh.boundary_facets)
    unit = (mesh.points - mesh.points.min(0)) / np.ptp(mesh.points, axis=0)
    xy = np.delete(unit, np.argmax(abs(normal)), axis=1)
    profile = (area > 0) * np.prod(4 * xy * (1 - xy), axis=1)
    if not np.any(profile > 1e-10):
        raise ValueError("Resolve the inlet interior.")
    direction = -normal if outlet else np.roll(abs(normal), 1)
    wall = speed * profile[boundary, None] * direction
    closure = FlowClosure(model=model, scale=scale)
    previous = np.zeros_like(mesh.points) if duration else None
    if time_tolerance is not None and (not duration or not 0 < time_tolerance < 1):
        raise ValueError("Choose a positive duration and a time tolerance between zero and one.")

    if model == "sst":
        from .fluidics import sst_step
        from scipy.spatial import cKDTree

        if not duration or time_tolerance is not None or not 0 < scale <= 1:
            raise ValueError("SST needs fixed transient steps and intensity in (0, 1].")
        if not 0 < viscosity < np.inf or not 0 < density < np.inf:
            raise ValueError("Supply positive finite viscosity and density.")
        span = np.ptp(mesh.points, axis=0)
        distances = []
        covered = np.zeros(len(mesh.points), dtype=bool)
        for axis, letter in enumerate("xyz"):
            for suffix, gap in (("_min", unit[:, axis]), ("_max", 1 - unit[:, axis])):
                covered |= gap < 1e-10
                if outlet is None or letter + suffix not in (inlet, outlet):
                    distances.append(gap * span[axis])
        if not covered[boundary].all():
            raise ValueError("SST currently requires a rectangular fluid box.")
        distance = np.min(distances, axis=0)
        walls = distance <= min(span) * 1e-10
        distance[walls] = 0
        if walls.all():
            raise ValueError("Resolve the wall layer with interior nodes.")
        fixed = np.flatnonzero(walls | (area > 0))
        kinetic = np.full(len(distance), 1.5 * (speed * scale) ** 2)
        omega = np.sqrt(kinetic) / (0.09**0.25 * 0.07 * min(span))
        kinetic[walls] = 0
        spacing = cKDTree(mesh.points[~walls]).query(mesh.points[walls])[0]
        omega[walls] = 60 * viscosity / (density * 0.075 * spacing**2)

    def advance(state, dt):
        return laminar_flow(mesh=mesh, density=density, viscosity=viscosity, closure=closure, boundary_velocity=wall, outlet=outlet, previous=state, dt=dt, porous_drag=drag, streamline=True)

    time = 0.0
    dt = duration / steps if duration else None
    for step in range(steps if time_tolerance is None else 300):
        if progress:
            progress(stage=f"3D momentum and continuity · {step + 1}/{steps}" if time_tolerance is None else f"Adaptive flow · {time / duration:.1%}")
        defect = None
        if model == "sst":
            transport = sst_step(mesh=mesh, velocity=previous, kinetic=kinetic, omega=omega, distance=distance, density=density, viscosity=viscosity, dt=dt, fixed=fixed)
            kinetic, omega, closure = transport["kinetic"], transport["omega"], transport["closure"]
        solution = advance(previous, dt)
        if time_tolerance is not None:
            half = advance(previous, dt / 2)
            fine = advance(half.velocity, dt / 2)
            defect = float(np.sqrt(np.mean(np.sum((solution.velocity - fine.velocity) ** 2, axis=1))) / speed)
            factor = np.clip(0.9 * np.sqrt(time_tolerance / max(defect, 1e-30)), 0.2, 2.0)
            if defect > time_tolerance:
                dt *= factor
                if dt < 1e-12 * duration:
                    raise ValueError("Adaptive flow step underflow. Check drive startup and tolerance.")
                continue
            solution = fine
        previous = solution.velocity
        time += dt or 0
        if accepted:
            accepted(time, defect, solution)
        if time_tolerance is not None:
            if duration - time <= 1e-14 * duration:
                break
            dt = min(dt * factor, duration - time)
    else:
        if time_tolerance is not None:
            raise ValueError("Adaptive flow exceeded 300 trials. Shorten duration or relax tolerance.")
    if not outlet:
        return solution, 0.0, 0.0
    return solution, float(-area @ solution.velocity @ normal), float(exit_area @ solution.velocity @ exit_normal)


def loaded_solid(*, mesh, young, poisson, clamp, face, traction, steps, stop=None, continuation="auto", history=None, linear_solver="direct", stability=False, indicators=None):
    """Apply outward dead traction (Pa) to a compressible neo-Hookean solid.

    stop is optional (plane name, initial clearance in m, penalty in Pa/m).
    Pass a dictionary for indicators to receive per-cell squared traction
    jumps for mesh marking. Stress is averaged over quadrature points.
    Returns the solid response, nodal penalty pressure in Pa, integrated
    stop force in N, peak penetration in m and clamp reaction vector in N.
    """
    young = _magnitude(young, "Pa")
    poisson = _magnitude(poisson, "dimensionless")
    traction = _magnitude(traction, "Pa")
    if face == clamp or not np.isfinite(traction):
        raise ValueError("Use finite traction and distinct loaded and fixed faces.")
    normal, area = plane_load(mesh, face)
    solid = ElasticSolid(space=mesh, young=young, poisson=poisson, clamp=clamp, method="nonlinear")
    wall = None
    if stop is not None:
        plane, gap, penalty = stop
        if plane == clamp or not 0 <= gap < np.inf:
            raise ValueError("Choose a free stop face and nonnegative clearance.")
        direction, _ = plane_load(mesh, plane)
        offset = np.max(mesh.points @ direction) + gap
        wall = (direction, offset, penalty)
    response = solid.finite_strain(forces=area[:, None] * normal * traction, wall=wall, steps=steps, continuation=continuation, history=history, linear_solver=linear_solver, stability=stability)
    if indicators is not None:
        from .mechanics import _traction_jumps

        indicators["traction"] = _traction_jumps(solid, response.displacement)
    pressure = np.zeros(len(area))
    penetration = 0.0
    if wall is not None:
        boundary = np.unique(mesh.boundary_facets)
        delta = np.maximum(0, (mesh.points[boundary] + response.displacement[boundary]) @ direction - offset)
        pressure[boundary] = penalty * delta
        penetration = float(delta.max())
    reaction = response.reactions[np.unique(mesh.boundary_facets[mesh.face_indices(name=clamp)])].sum(0)
    return response, pressure, float(mesh.integral_weights(boundary=True) @ pressure), penetration, reaction


def natural_convection(*, mesh, density, viscosity, conductivity, capacity, expansion, hot, cold, tolerance=1e-5, iterations=60, progress=None):
    """Steady enclosed convection, fixed temperatures at ±X, gravity along −Z.

    Use SI units including volumetric heat capacity in J/(m³ K). The other
    sides are adiabatic. Return flow, nodal kelvin and fixed-point residuals.
    """
    density = _magnitude(density, "kg/m**3")
    viscosity = _magnitude(viscosity, "Pa*s")
    conductivity = _magnitude(conductivity, "W/(m*K)")
    capacity = _magnitude(capacity, "J/(K*m**3)")
    expansion = _magnitude(expansion, "1/K")
    hot = _magnitude(hot, "K")
    cold = _magnitude(cold, "K")
    from .continuum import EnthalpyHeat
    from ._native import ConvergenceError

    if not (0 < cold < hot < np.inf and 0 <= expansion * (hot - cold) <= 0.1 and 0 < tolerance < 1 and 0 < capacity < np.inf and 0 < conductivity < np.inf):
        raise ValueError("Check temperatures and properties. Require β ΔT ≤ 0.1.")
    x = mesh.points[:, 0]
    temperature = hot - (hot - cold) * (x - x.min()) / np.ptp(x)
    fixed = np.flatnonzero((plane_load(mesh, "x_min")[1] + plane_load(mesh, "x_max")[1]) > 0)
    heat = EnthalpyHeat(mesh=mesh, conductivity=conductivity, capacity=capacity)
    wall = np.zeros((len(np.unique(mesh.boundary_facets)), 3))
    history = []
    previous = np.zeros_like(mesh.points)
    for step in range(iterations):
        if progress:
            progress(stage=f"Buoyancy and heat transfer · {step + 1}/{iterations}")
        flow = laminar_flow(mesh=mesh, density=density, viscosity=viscosity, closure=FlowClosure(model="newtonian", scale=0), temperature=temperature, boundary_velocity=wall, expansion=expansion, reference=(hot + cold) / 2, gravity=[0, 0, -9.80665], streamline=True)
        target = heat.solve(initial=temperature, fixed=fixed, temperature=temperature[fixed], velocity=flow.velocity[mesh.cells].mean(1)).values
        if target.min() < cold - 1e-6 or target.max() > hot + 1e-6:
            raise ValueError("Temperature overshoot. Refine the cavity mesh.")
        thermal = np.max(abs(target - temperature)) / (hot - cold)
        momentum = np.linalg.norm(flow.velocity - previous) / max(np.linalg.norm(flow.velocity), 1e-20)
        history.append(float(max(thermal, momentum)))
        if history[-1] <= tolerance:
            return flow, temperature, history
        temperature = 0.5 * (target + temperature)
        previous = flow.velocity
    raise ConvergenceError("Buoyancy and heat transfer did not converge")


def prestressed_solid(*, mesh, young, poisson, clamp, face, traction, density):
    """Linear dead-load geometric stiffness, first frequency and buckling.

    Use Pa, metres and kg/m³. Return the linear reference solution, first
    positive buckling multiplier (None without compression), lowest loaded
    frequency (Hz) and unit-peak modal displacement. Small models only.
    """
    young = _magnitude(young, "Pa")
    poisson = _magnitude(poisson, "dimensionless")
    traction = _magnitude(traction, "Pa")
    density = _magnitude(density, "kg/m**3")
    if len(mesh.points) * 3 > 2000 or not 0 < density < np.inf or face == clamp:
        raise ValueError("Require positive density, distinct faces and at most 2000 displacement unknowns.")
    from .forms import AffineElements

    solid = ElasticSolid(space=mesh, young=young, poisson=poisson, clamp=clamp)
    normal, area = plane_load(mesh, face)
    base = solid.solve(nodal_force=traction * area[:, None] * normal)
    free = np.setdiff1d(np.arange(solid.indices.size), solid.fixed)
    take = np.ix_(free, free)
    stiffness = solid.matrix.toarray()[take]
    stress = AffineElements(space=mesh).tensor_stiffness(tensor=base.stress).toarray()
    geometric = np.kron(np.eye(3), stress)[take]
    scale = np.linalg.inv(np.linalg.cholesky(stiffness))
    spectrum = np.linalg.eigvalsh(-scale @ geometric @ scale.T)
    factor = 1 / spectrum[-1] if spectrum[-1] > 1e-10 * np.max(abs(spectrum)) else None
    if factor is not None and factor <= 1:
        raise ValueError("Reference load reaches the first buckling instability. Reduce the applied load.")
    mass = np.kron(np.eye(3), mesh.mass(coefficient=density).toarray())[take]
    scale = np.linalg.inv(np.linalg.cholesky(mass))
    values, modes = np.linalg.eigh(scale @ (stiffness + geometric) @ scale.T)
    if values[0] <= 0:
        raise ValueError("No stable prestressed mode.")
    vector = np.zeros(solid.indices.size)
    vector[free] = scale.T @ modes[:, 0]
    mode = vector[solid.indices]
    return base, factor, np.sqrt(values[0]) / (2 * np.pi), mode / np.linalg.norm(mode, axis=1).max()


def compliance_design(*, mesh, fixed, face, intensity, coefficient, fill, radius, iterations, poisson=None, progress=None):
    """Minimize compliance of a box using a volume-constrained density filter.

    Scalar transport uses boundary heat flux in W/m² and conductivity in
    W/(m K). A specified Poisson ratio selects normal traction in Pa and
    Young modulus in Pa. The weak phase retains 1% of the solid coefficient.
    Returns cell fill fractions, physical response, normalized loss history
    and maximum absolute error of the initial directional derivatives.
    """
    from .topology import DensityFilter
    from .material_design import material_response

    if not (0 < coefficient < np.inf and np.isfinite(intensity) and intensity and fixed != face):
        raise ValueError("Check load, solid coefficient and distinct fixed and loaded faces.")
    if not 0.01 <= fill <= 0.99 or type(iterations) is not int or not 1 <= iterations <= 40:
        raise ValueError("Use 1–99% fill and 1–40 iterations.")
    if len(mesh.cells) > 4000:
        raise ValueError("Reduce the design mesh to 4,000 cells before filtering.")
    normal, area = plane_load(mesh, face)
    load = intensity * (area if poisson is None else area[:, None] * normal)
    design = DensityFilter(points=mesh.points[mesh.cells].mean(1), radius=radius, volumes=mesh.measures)

    def response(density):
        material = coefficient * (0.01 + 0.99 * density**3)
        return material_response(space=mesh, fixed=fixed, load=load, poisson=poisson, coefficient=material)

    initial = np.full(len(mesh.cells), fill)
    scale = response(initial).value
    if not scale > 0:
        raise ValueError("Load has zero compliance.")

    def evaluate(density):
        state = response(density)
        return state.value / scale, state.gradient * (2.97 * coefficient / scale) * density**2

    if progress:
        progress(stage="Checking projected compliance gradient")
    seed = np.zeros(len(initial))
    rho, back = design.project(parameters=seed, fill=fill)
    gradient = back(evaluate(rho)[1])
    errors = []
    for direction in np.random.default_rng(42).choice([-1.0, 1.0], size=(2, len(seed))):
        for h in (1e-4, 5e-5):
            plus, minus = [design.project(parameters=step * direction, fill=fill)[0] for step in (h, -h)]
            finite = (response(plus).value - response(minus).value) / (2 * h * scale)
            exact = gradient @ direction
            if not np.isclose(exact, finite, rtol=2e-4, atol=1e-7):
                raise ValueError("Filtered compliance gradient check failed.")
            errors.append(abs(finite - exact))
    if progress:
        progress(stage="Optimizing projected material density")
    density, result = design.minimize(evaluate=evaluate, fill=fill, stages=(1.0,), iterations=iterations)[0]
    return density, response(density), result.objectives, float(max(errors))


def planar_apertures(*, mesh):
    """Group edge-connected coplanar exterior triangles in any orientation.

    Returns (facet indices, centroid in metres, area in m²) per patch.
    Discard isolated pad triangles with no interior mode resolution.
    MaxwellVolume subsequently checks aperture connectivity and PEC rims.
    """
    facets = mesh.boundary_facets
    vertices = mesh.points[facets]
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    areas = np.linalg.norm(normals, axis=1) * 0.5
    normals /= 2 * areas[:, None]
    tolerance = np.linalg.norm(np.ptp(mesh.points, axis=0)) * 1e-10
    edges = {}
    neighbors = [[] for _ in facets]
    for i, face in enumerate(facets):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            edge = tuple(sorted((face[a], face[b])))
            if edge in edges:
                j = edges[edge]
                neighbors[i].append(j)
                neighbors[j].append(i)
            else:
                edges[edge] = i
    seen = set()
    patches = []
    for i, normal in enumerate(normals):
        if i in seen:
            continue
        group = [i]
        seen.add(i)
        for j in group:
            for n in neighbors[j]:
                if n in seen or abs(normal @ normals[n]) < 1 - 1e-10:
                    continue
                if max(abs((vertices[n] - vertices[i, 0]) @ normal)) <= tolerance:
                    group.append(n)
                    seen.add(n)
        if len(group) < 3:
            continue
        ids = np.asarray(group, dtype=int)
        center = np.average(vertices[ids].mean(axis=1), weights=areas[ids], axis=0)
        patches.append((ids, center, float(areas[ids].sum())))
    return sorted(patches, key=lambda p: -p[2])
