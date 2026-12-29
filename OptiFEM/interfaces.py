"""Moving interfaces for fluid experiments in SI units."""

import numpy as np
from .space import FunctionSpace
from .continuum import laminar_flow, FlowClosure
from .core.arrays import _magnitude, _real
from ._native import ConvergenceError


def droplet_step(*, phase, velocity, size, dt, density, viscosity, tension, thickness, mobility) -> dict[str, object]:
    """Advance periodic two-phase Cahn–Hilliard/Navier–Stokes flow.

    Parameters
    ----------
    phase : array_like
        Diffuse order parameter (nx, ny) or (nx, ny, nz), with bulk states ±1.
    velocity : array_like
        Collocated velocity in m/s, shape (*phase.shape, dimension).
    size : array_like
        Period lengths in metres, one per axis. Omit repeated endpoints.
    dt : float
        Time step in seconds.
    density, viscosity : float or pair
        Density (kg/m³) and viscosity (Pa s) as common values or
        phase (-1,+1) pairs. Contrast uses explicit symmetric viscous
        stress and a variable-coefficient pressure projection.
    tension, thickness, mobility : float
        Interfacial tension in N/m, diffuse thickness parameter in m,
        and constant mobility in m²/(Pa s).

    Returns
    -------
    dict
        Updated phase, projected velocity and free plus kinetic energy
        in J (J/m in 2D). Fourier collocation with explicit advection,
        capillarity and cubic term, implicit biharmonic and viscous terms.
        Check convergence in space, time and interface thickness. Periodic
        cells only. No wetting law. Use modest contrasts and resolve the interface.
    """
    phase = _magnitude(phase, "dimensionless")
    velocity = _magnitude(velocity, "m/s")
    size = _magnitude(size, "m")
    dt = _magnitude(dt, "s")
    density = _magnitude(density, "kg/m**3")
    viscosity = _magnitude(viscosity, "Pa*s")
    tension = _magnitude(tension, "N/m")
    thickness = _magnitude(thickness, "m")
    mobility = _magnitude(mobility, "m**2/(Pa*s)")
    phi = _real(values=phase, name="phase")
    speed = _real(values=velocity, name="velocity")
    lengths = _real(values=size, name="size")
    dim = phi.ndim
    if dim not in (2, 3) or min(phi.shape) < 8 or speed.shape != (*phi.shape, dim) or lengths.shape != (dim,) or np.any(lengths <= 0):
        raise ValueError("Check phase, velocity and periodic lengths.")
    densities = np.broadcast_to(_real(values=density, name="densities"), (2,))
    viscosities = np.broadcast_to(_real(values=viscosity, name="viscosities"), (2,))
    variable = np.ptp(densities) > 0 or np.ptp(viscosities) > 0
    density, viscosity = densities[0], viscosities[0]
    if not all(0 < v < np.inf for v in (dt, *densities, *viscosities, tension, thickness, mobility)):
        raise ValueError("Use positive finite time and two-phase properties.")
    spacing = lengths / phi.shape
    if thickness < spacing.max() or dt * np.max(np.sum(abs(speed) / spacing, axis=-1)) > 0.35:
        raise ValueError("Resolve the interface and reduce the advection step.")
    axes = tuple(range(dim))
    frequencies = [2 * np.pi * np.fft.fftfreq(n, d=h) for n, h in zip(phi.shape, spacing)]
    wave = np.stack(np.meshgrid(*frequencies, indexing="ij"), axis=-1)
    square = np.sum(wave**2, axis=-1)
    # First derivatives of a real Nyquist component vanish at the nodes.
    for axis, n in enumerate(phi.shape):
        if n % 2 == 0:
            wave[..., axis][tuple(n // 2 if i == axis else slice(None) for i in axes)] = 0
    denominator = np.sum(wave**2, axis=-1)
    coefficient = 3 * tension / (2 * np.sqrt(2) * thickness)
    if dt * mobility * coefficient / thickness**2 > 0.2:
        raise ValueError("Reduce the chemical relaxation time step.")
    spectrum = np.fft.fftn(phi)
    nonlinear = np.fft.fftn(phi**3 - phi)
    chemical = coefficient * np.fft.ifftn(nonlinear + thickness**2 * square * spectrum).real
    transport = 1j * np.sum(wave * np.fft.fftn(phi[..., None] * speed, axes=axes), axis=-1)
    change = transport + mobility * coefficient * square * nonlinear
    updated = (spectrum - dt * change) / (1 + dt * mobility * coefficient * thickness**2 * square**2)
    order = np.fft.ifftn(updated).real
    gradient = np.fft.ifftn(1j * wave * spectrum[..., None], axes=axes).real
    if variable:
        slope = (densities[1] - densities[0]) / 2
        old_density = densities.mean() + slope * phi
        new_density = densities.mean() + slope * order
        dynamic = viscosities.mean() + 0.5 * (viscosities[1] - viscosities[0]) * phi
        if min(old_density.min(), new_density.min(), dynamic.min()) <= 0:
            raise ValueError("Phase overshoot made material properties nonpositive.")
        if dt * dynamic.max() * square.max() / min(old_density.min(), new_density.min()) > 0.45:
            raise ValueError("Reduce the explicit two-phase stress step.")

        def derivative(field):
            """Periodic collocation gradient of a real scalar."""
            return np.fft.ifftn(1j * wave * np.fft.fftn(field)[..., None], axes=axes).real

        def divergence(field):
            """Periodic collocation divergence of a real vector."""
            return np.fft.ifftn(1j * np.sum(wave * np.fft.fftn(field, axes=axes), axis=-1)).real

        # The same diffusive phase flux transports mass and momentum.
        potential = coefficient * np.fft.ifftn(nonlinear + thickness**2 * square * updated).real
        flux = old_density[..., None] * speed - mobility * slope * derivative(potential)
        gradients = np.stack([derivative(speed[..., i]) for i in axes], axis=-2)
        stress = dynamic[..., None, None] * (gradients + gradients.swapaxes(-1, -2))
        body = chemical[..., None] * gradient
        body -= body.mean(axis=axes, keepdims=True)
        for i in axes:
            body[..., i] += divergence(stress[..., i, :] - speed[..., i, None] * flux)
        result = (old_density[..., None] * speed + dt * body) / new_density[..., None]

        # Precondition pressure corrections with a constant Laplace inverse.
        def inverse_laplacian(field):
            return np.fft.ifftn(np.fft.fftn(field) / np.where(denominator > 0, denominator, np.inf)).real

        residual = -divergence(result)
        target = 1e-10 * max(np.linalg.norm(residual), np.linalg.norm(result) / lengths.max())
        direction = inverse_laplacian(residual)
        previous = np.sum(direction * residual)
        for _ in range(120):
            if np.linalg.norm(residual) <= target:
                break
            correction = derivative(direction) / new_density[..., None]
            product = -divergence(correction)
            curvature = np.sum(direction * product)
            if not curvature > 0:
                raise RuntimeError("Two-phase pressure projection broke down.")
            step = previous / curvature
            result -= step * correction
            residual -= step * product
            change = inverse_laplacian(residual)
            current = np.sum(change * residual)
            direction = change + (current / previous) * direction
            previous = current
        else:
            raise ConvergenceError("Two-phase pressure projection did not converge.")
        density = new_density
    else:
        body = chemical[..., None] * gradient / density
        # Remove roundoff and aliasing in the net internal force on a periodic cell.
        body -= body.mean(axis=axes, keepdims=True)
        rhs = np.fft.fftn(speed + dt * body, axes=axes)
        for axis in axes:
            rhs -= dt * 1j * wave[..., axis, None] * np.fft.fftn(speed * speed[..., axis, None], axes=axes)
        rhs -= wave * (np.sum(wave * rhs, axis=-1) / np.where(denominator > 0, denominator, 1))[..., None]
        result = np.fft.ifftn(rhs / (1 + dt * viscosity / density * square[..., None]), axes=axes).real
    energy = coefficient * (0.25 * np.mean((order**2 - 1) ** 2) + 0.5 * thickness**2 * np.sum(square * abs(updated) ** 2) / phi.size**2) + 0.5 * np.mean(density * np.sum(result**2, axis=-1))
    if not np.isfinite(energy) or np.max(abs(order)) > 2:
        raise ValueError("Phase field unstable. Reduce the step and refine the interface.")
    return dict(phase=order, velocity=result, energy=float(energy * np.prod(lengths)))


def membrane_step(*, mesh, previous, displacement, speed, dt, density, viscosity, areal_mass, tension, pressure, damping=0, boundary_velocity=0, closure=None) -> dict[str, object]:
    """Couple a tensioned triangular roof to an ALE duct with a fixed +X outlet.

    Parameters
    ----------
    mesh, previous
        Undeformed linear tetrahedral duct and physical nodal velocities
        (nodes,3) in m/s. Columns must align vertically with roof vertices.
    displacement, speed : array_like
        Previous vertical deflection in m and speed in m/s, one per free
        roof vertex in increasing global ID order. Scalars initialize all.
    dt, density, viscosity
        Step in s, fluid density in kg/m³ and dynamic viscosity in Pa s.
    areal_mass, tension, pressure, damping
        Mass per area (kg/m²), constant in-plane tension (N/m), external
        loading toward +Z (Pa, scalar or per free node), damping (Pa s/m).
    boundary_velocity, closure
        Base boundary velocity in m/s and optional flow closure. Prescribe
        zero baseline velocity on the roof.

    Returns
    -------
    dict
        Updated mesh, flow, nodes, displacement, speed, fluid force in N
        per free vertex and relative force residual. The perimeter is fixed.
        Small slopes, lumped mass, linear membrane, dense structural solve.
    """
    previous = _magnitude(previous, "m/s")
    displacement = _magnitude(displacement, "m")
    speed = _magnitude(speed, "m/s")
    dt = _magnitude(dt, "s")
    density = _magnitude(density, "kg/m**3")
    viscosity = _magnitude(viscosity, "Pa*s")
    areal_mass = _magnitude(areal_mass, "kg/m**2")
    tension = _magnitude(tension, "N/m")
    pressure = _magnitude(pressure, "Pa")
    damping = _magnitude(damping, "Pa*s/m")
    boundary_velocity = _magnitude(boundary_velocity, "m/s")
    if mesh.points.shape[1] != 3 or mesh.order != 1 or not all(0 < v < np.inf for v in (dt, areal_mass, tension)) or not 0 <= damping < np.inf:
        raise ValueError("Use a linear 3D duct and physical membrane properties.")
    faces = mesh.boundary_facets
    roof = mesh.face_indices(name="z_max")
    triangles = faces[roof]
    ids = np.setdiff1d(triangles, np.delete(faces, roof, axis=0))
    if not ids.size:
        raise ValueError("Resolve interior roof vertices.")
    locations = {tuple(mesh.points[node, :2]): i for i, node in enumerate(ids)}
    columns = np.array([locations.get(tuple(point), -1) for point in mesh.points[:, :2]])
    height = mesh.points[:, 2]
    fraction = (height - height.min()) / np.ptp(height)
    triangles_xy = mesh.points[triangles, :2]
    edge = triangles_xy[:, 1:] - triangles_xy[:, :1]
    area = abs(np.linalg.det(edge)) / 2
    gradients = np.linalg.inv(edge).transpose(0, 2, 1)
    gradients = np.concatenate((-gradients.sum(1, keepdims=True), gradients), axis=1)
    local = tension * area[:, None, None] * (gradients @ gradients.transpose(0, 2, 1))
    free = columns[triangles]
    matrix = np.zeros((len(ids) + 1, len(ids) + 1))
    np.add.at(matrix, (free[:, :, None], free[:, None, :]), local)
    stiffness = matrix[:-1, :-1]
    weights = np.zeros(len(ids) + 1)
    np.add.at(weights, free, area[:, None] / 3)
    weights = weights[:-1]
    position, rate, external = [np.broadcast_to(_real(values=v, name="membrane state"), ids.shape) for v in (displacement, speed, pressure)]
    impedance = np.diag(weights * (areal_mass / dt + damping)) + dt * stiffness
    load = weights * (areal_mass / dt * rate + external) - stiffness @ position
    old = mesh.points.copy()
    old[:, 2] += fraction * np.r_[position, 0][columns]
    boundary = np.unique(faces)
    imposed = np.broadcast_to(_real(values=boundary_velocity, name="boundary velocity"), (len(boundary), 3)).copy()
    if np.any(imposed[np.searchsorted(boundary, ids)]):
        raise ValueError("Keep the roof baseline stationary.")
    inverse = np.linalg.inv(impedance)
    trial = rate.copy()
    prior = None
    for _ in range(40):
        points = old.copy()
        points[:, 2] += dt * fraction * np.r_[trial, 0][columns]
        current = FunctionSpace(points=points, cells=mesh.cells)
        imposed[np.searchsorted(boundary, ids), 2] = trial
        flow = laminar_flow(mesh=current, previous=previous, previous_points=old, dt=dt, density=density, viscosity=viscosity, outlet="x_max", boundary_velocity=imposed, closure=closure or FlowClosure(model="newtonian"))
        feedback = -flow.reactions[ids, 2]
        residual = impedance @ trial - load - feedback
        defect = np.linalg.norm(residual) / max(np.linalg.norm(load), np.linalg.norm(feedback), 1e-20)
        if defect < 1e-6:
            return dict(mesh=current, flow=flow, nodes=ids, displacement=position + dt * trial, speed=trial, force=feedback, residual=defect)
        if prior is not None:
            delta = residual - prior[1]
            if not delta @ delta:
                break
            inverse += np.outer(trial - prior[0] - inverse @ delta, delta) / (delta @ delta)
        prior = trial, residual
        trial = trial - inverse @ residual
    raise RuntimeError("Reduce the membrane step to converge coupled reactions.")
