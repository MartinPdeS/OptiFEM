"""Time-resolved two-dimensional cylinder wake for the digital laboratory."""

import numpy as np
from .core.arrays import _magnitude


directions = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
opposite = [0, 3, 4, 1, 2, 7, 8, 5, 6]
weights = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)[:, None, None]
cx, cy = np.array(directions).T[:, :, None, None]


def _advance(*, populations, density, u, v, wall, relaxation):
    """Collide and stream one D2Q9 step with full-way solid bounce-back."""
    projection = cx * u + cy * v
    departure = populations - weights * density * (1 + 3 * projection + 4.5 * projection**2 - 1.5 * (u * u + v * v))
    diagonal = departure[5:].sum(axis=0)
    stress = np.sqrt((departure[1] + departure[3] + diagonal) ** 2 + (departure[2] + departure[4] + diagonal) ** 2 + 2 * (departure[5] - departure[6] + departure[7] - departure[8]) ** 2)
    # Smagorinsky viscosity from the non-equilibrium momentum flux.
    tau = 0.5 * (relaxation + np.sqrt(relaxation**2 + 18 * np.sqrt(2) * 0.18**2 * stress / density))
    incident = populations[:, wall]
    populations -= departure / tau
    populations[:, wall] = incident[opposite]
    for index, (dx, dy) in enumerate(directions[1:], 1):
        populations[index] = np.roll(populations[index], (dy, dx), axis=(0, 1))


def cylinder_wake(*, reynolds, diameter, speed):
    """Integrate a confined cylinder wake with a D2Q9 lattice and eddy viscosity.

    Parameters
    ----------
    reynolds : float
        Reynolds number based on the inlet speed and cylinder diameter.
    diameter : int
        Lattice intervals across the obstacle (6, 8, 10, 12, 16 or 20).
    speed : float
        Inlet speed in m/s for a 10 mm cylinder.

    Returns
    -------
    dict
        Dimensionless mean drag, output times in seconds and vorticity
        frames in inverse seconds. Periodic transverse boundaries model
        an array. This coarse planar closure cannot recover 3D turbulence.
    """
    if not (100 <= reynolds <= 3900 and 0.1 <= speed <= 2 and isinstance(diameter, (int, np.integer)) and diameter in (6, 8, 10, 12, 16, 20)):
        raise ValueError("Outside the cylinder demonstration range.")
    inlet = 0.08
    y, x = np.indices((6 * diameter, 12 * diameter))
    wall = (x - 3 * diameter + 0.5) ** 2 + (y - 3 * diameter + 0.5) ** 2 <= (diameter / 2) ** 2
    baseline = weights * (1 + 3 * cx * inlet + (4.5 * cx**2 - 1.5) * inlet**2)
    populations = np.broadcast_to(baseline, (9, *wall.shape)).copy()
    populations[:, wall] = weights[:, 0]
    # A short transverse pulse breaks exact reflection symmetry.
    pulse = 0.004 * np.exp(-((x / diameter - 2) ** 2 + (y / diameter - 3) ** 2))
    populations[2] += pulse / 2
    populations[4] -= pulse / 2
    relaxation = 0.5 + 3 * inlet * diameter / reynolds
    frames, times, forces = [], [], []
    stride = 5 * diameter  # All lattices advance 0.4 convective units per frame.
    for step in range(80 * stride):
        density = populations.sum(axis=0)
        u = (populations[1] - populations[3] + populations[5] - populations[6] - populations[7] + populations[8]) / density
        v = (populations[2] - populations[4] + populations[5] + populations[6] - populations[7] - populations[8]) / density
        if step >= 48 * stride and step % stride == 0:
            curl = np.gradient(v, axis=1) - np.gradient(u, axis=0)
            curl[wall] = 0
            frames.append((curl * speed * diameter / (0.01 * inlet)).round(3).tolist())
            times.append(step * 0.01 * inlet / (diameter * speed))
        if step >= 48 * stride:
            forces.append(4 * np.sum(cx[:, 0] * populations[:, wall]) / (diameter * inlet**2))
        _advance(populations=populations, density=density, u=u, v=v, wall=wall, relaxation=relaxation)
        populations[:, :, 0] = baseline[:, :, 0]
        populations[:, :, -1] = populations[:, :, -2]
        if step % stride == 0 and not (density.min() > 0.7 and density.max() < 1.3):
            raise ValueError("Wake left the weakly compressible regime.")
    return dict(drag=float(np.mean(forces)), frames=frames, times=times)


class WakeRangeError(ValueError):
    """Report a failed wake discretization check and the input to review.

    Parameters
    ----------
    title, detail, advice : str
        Problem, measured limit and next step in plain language.
    parameter : str
        Input name for a caller that can navigate to the affected setting.
    """

    def __init__(self, *, title, detail, advice, parameter):
        super().__init__(f"{title}. {detail} {advice}")
        self.diagnostic = dict(title=title, detail=detail, advice=advice, parameter=parameter)


def _wake_scales(*, spacing, speed, viscosity, density, duration, intervals):
    """Return substeps per snapshot, step in seconds, lattice speed and relaxation time."""
    stride = max(1, int(np.ceil(duration * speed / (0.075 * spacing * intervals))))
    dt = duration / (stride * intervals)
    return stride, dt, speed * dt / spacing, 0.5 + 3 * viscosity / density * dt / spacing**2


def channel_wake(*, mesh, speed, viscosity, density, duration, resolution, intervals=24, progress=None) -> dict[str, object]:
    """Compute a planar unsteady channel wake with a Smagorinsky lattice model.

    Parameters
    ----------
    mesh : FunctionSpace
        Fluid-only linear triangles in metres. Holes and side walls are
        stationary solids. Both vertical ends must be fully open.
    speed : float
        Peak parabolic inlet speed in m/s.
    viscosity, density : float
        Molecular dynamic viscosity in Pa s and fluid density in kg/m³.
    duration : float
        Recording duration in seconds after two nominal transit times.
    resolution : int
        Approximate lattice intervals along the channel length.
    intervals : int
        Equal output intervals across the recording window.
    progress : callable, optional
        Receives completed and total lattice steps.

    Returns
    -------
    dict
        Nodal velocity (intervals+1, nodes, 2) in m/s, gauge pressure
        (intervals+1, nodes) in Pa, vorticity of the same shape in 1/s, times in seconds relative to the
        recording start, spacing in metres and final flux imbalance.
        The outlet extrapolates velocity with weak pressure relaxation. Boundaries are
        stair-stepped on the lattice. This planar model cannot resolve
        three-dimensional turbulence or subgrid particle dispersion.
    """
    speed = _magnitude(speed, "m/s")
    viscosity = _magnitude(viscosity, "Pa*s")
    density = _magnitude(density, "kg/m**3")
    duration = _magnitude(duration, "s")
    if type(resolution) is int and resolution < 16:
        raise WakeRangeError(title="Wake grid too coarse", detail=f"The requested resolution is {resolution}. The wake solver requires at least 16 intervals along the channel.", advice="Increase the resolution to at least 16 and allow 12 intervals across the height.", parameter="resolution")
    if not all(0 < value < np.inf for value in (speed, viscosity, density, duration)) or type(resolution) is not int or not 16 <= resolution <= 256 or type(intervals) is not int or not 2 <= intervals <= 64:
        raise ValueError("Check positive flow inputs, lattice resolution (16–256) and output intervals (2–64).")
    points = mesh.points
    if points.shape[1] != 2 or mesh.cells.shape[1] != 3:
        raise ValueError("Use planar fluid triangles.")
    length, height = np.ptp(points, axis=0)
    if not 1 <= length / height <= 16:
        raise ValueError("Use a channel between 1 and 16 heights long.")
    ny = round(resolution * height / length)
    if ny < 12:
        minimum = int(np.ceil(12 * length / height))
        raise WakeRangeError(title="Too few cells across the channel", detail=f"Resolution {resolution} gives {ny} intervals across the height. Wake flow requires at least 12.", advice=f"Increase resolution to {minimum} or higher.", parameter="resolution")
    spacing = height / ny
    nx = round(length / spacing)
    inputs = dict(speed=speed, viscosity=viscosity, density=density, intervals=intervals)
    stride, dt, inlet, relaxation = _wake_scales(spacing=spacing, duration=duration, **inputs)
    if not 0.5001 <= relaxation <= 1.8 or inlet < 0.005:
        failures = []
        if inlet < 0.005:
            failures.append(f"Fluid at the inlet moves {inlet:.4g} cells per step. The minimum is 0.005.")
        if not 0.5001 <= relaxation <= 1.8:
            failures.append(f"The lattice relaxation time is {relaxation:.8g} steps. The allowed range is 0.5001 to 1.8.")
        detail = " ".join(failures)
        # Test the rounded suggestion with the same substep rule as the solve.
        # Keep the fluid and inlet unchanged when a numerical adjustment suffices.
        if stride == 1 and (inlet < 0.005 or relaxation < 0.5001):
            window = float(f"{intervals * max(0.04 * spacing / speed, 0.00012 * density * spacing**2 / (3 * viscosity)):.4g}")
            _, _, trial_speed, trial_tau = _wake_scales(spacing=spacing, duration=window, **inputs)
            if trial_speed >= 0.005 and 0.5001 <= trial_tau <= 1.8 and (np.ceil(2 * nx / trial_speed) + intervals) * nx * ny <= 180_000_000:
                current = f"{duration * 1e6:.5g} µs" if duration < 0.001 else f"{duration * 1000:.5g} ms"
                raise WakeRangeError(title="Recording window too short", detail=detail, advice=f"At {current}, the time between frames is too short for this grid. Try {window * 1000:.5g} ms and solve again.", parameter="duration")
        for candidate in sorted(range(16, 257), key=lambda value: abs(value - resolution)):
            rows = round(candidate * height / length)
            if rows < 12:
                continue
            trial_stride, _, trial_speed, trial_tau = _wake_scales(spacing=height / rows, duration=duration, **inputs)
            if trial_speed < 0.005 or not 0.5001 <= trial_tau <= 1.8:
                continue
            columns = round(length / (height / rows))
            if (np.ceil(2 * columns / trial_speed) + intervals * trial_stride) * columns * rows <= 180_000_000:
                raise WakeRangeError(title="Wake grid incompatible with the flow", detail=detail, advice=f"Try resolution {candidate} instead of {resolution}. Check that the mesh still resolves obstacles and gaps.", parameter="resolution")
        raise WakeRangeError(title="No compatible wake grid", detail=detail, advice=f"Verify the inlet speed ({speed * 1000:.5g} mm/s) and viscosity ({viscosity * 1000:.5g} mPa s). For steady low-speed flow, choose Laminar.", parameter="model")
    warm = int(np.ceil(2 * nx / inlet))
    total = warm + intervals * stride
    work = total * nx * ny
    if work > 180_000_000:
        raise WakeRangeError(title="Wake calculation too large", detail=f"This run needs {work:,} cell updates. The limit is 180,000,000.", advice=f"Reduce resolution below {resolution} to reduce both the grid size and the number of warm-up steps.", parameter="resolution")
    # Even-odd crossings of all exterior edges include internal holes and wall baffles.
    edges, counts = np.unique(np.sort(mesh.cells[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)), axis=0, return_counts=True)
    boundary = edges[counts == 1]
    coordinates = (points - points.min(axis=0)) * [nx / length, ny / height]
    start, end = coordinates[boundary].transpose(1, 0, 2)
    x = np.arange(nx + 1)
    wall = np.ones((ny + 1, nx + 1), dtype=bool)
    wall[1:-1, [0, -1]] = False
    for row in range(1, ny):
        crosses = (start[:, 1] > row) != (end[:, 1] > row)
        a, b = start[crosses], end[crosses]
        cuts = np.sort(a[:, 0] + (row - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
        if len(cuts) < 2 or cuts[0] > 1e-6 or cuts[-1] < nx - 1e-6:
            raise ValueError("Keep both channel ends clear of obstacles.")
        wall[row, 1:-1] = np.searchsorted(cuts, x[1:-1]) % 2 == 0
    if wall[1:-1, 1:-1].all(axis=0).any() or wall[1:-1, [1, -2]].any():
        raise ValueError("Leave a resolved flow passage and clearance at both ends.")
    fixed = np.unique(boundary[~(np.isclose(start[:, 0], end[:, 0]) & (np.isclose(start[:, 0], 0) | np.isclose(start[:, 0], nx)))])
    if len(fixed) and np.any((coordinates[fixed, 1] > 1e-6) & (coordinates[fixed, 1] < ny - 1e-6)) and not wall[1:-1].any():
        raise ValueError("Refine the mesh to resolve the obstacle.")
    # Bilinear sampling from lattice nodes onto the fitted fluid mesh.
    ix, iy = np.minimum(coordinates.astype(int), [nx - 1, ny - 1]).T
    fx, fy = coordinates.T - [ix, iy]
    nodes = (iy * (nx + 1) + ix)[:, None] + [0, 1, nx + 1, nx + 2]
    blend = np.column_stack(((1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy))
    y = np.arange(ny + 1)[:, None] / ny
    profile = inlet * 4 * y * (1 - y)
    u = np.where(wall, 0, profile)
    # A small initial cross-current seeds instability without forcing a frequency.
    v = np.where(wall, 0, 0.04 * profile * np.exp(-(((x / nx - 0.2) * 10) ** 2)))
    projection = cx * u + cy * v
    populations = weights * (1 + 3 * projection + 4.5 * projection**2 - 1.5 * (u**2 + v**2))
    velocity = np.empty((intervals + 1, len(points), 2))
    pressure = np.empty(velocity.shape[:2])
    vorticity = np.empty_like(pressure)
    for step in range(total + 1):
        rho = populations.sum(axis=0)
        if step % stride == 0 or step == total:
            if not (rho.min() > 0.75 and rho.max() < 1.25):
                raise WakeRangeError(
                    title="Wake became unstable",
                    detail=f"At step {step:,}, relative density ranged from {rho.min():.4g} to {rho.max():.4g}. It must stay between 0.75 and 1.25.",
                    advice="Check for narrow or blocked passages. Increase the global resolution to better resolve the flow passage.",
                    parameter="resolution",
                )
            if progress:
                progress(step, total)
        u = (populations[1] - populations[3] + populations[5] - populations[6] - populations[7] + populations[8]) / rho
        v = (populations[2] - populations[4] + populations[5] + populations[6] - populations[7] - populations[8]) / rho
        if step >= warm and (step - warm) % stride == 0:
            frame = (step - warm) // stride
            u[wall] = v[wall] = 0
            for axis, component in enumerate((u, v)):
                velocity[frame, :, axis] = (component.ravel()[nodes] * blend).sum(axis=1) * spacing / dt
            velocity[frame, fixed] = 0
            curl = (np.gradient(v, axis=1) - np.gradient(u, axis=0)) / dt
            vorticity[frame] = (curl.ravel()[nodes] * blend).sum(axis=1)
            rho[wall] = 1
            pressure[frame] = ((rho.ravel()[nodes] * blend).sum(axis=1) - rho[1:-1, -1].mean()) * density * (spacing / dt) ** 2 / 3
            if step == total:
                break
        _advance(populations=populations, density=rho, u=u, v=v, wall=wall, relaxation=relaxation)
        # Zou-He velocity inlet, extrapolate at the exit with weak density relaxation.
        f = populations[:, 1:-1, 0]
        speed_in = profile[1:-1, 0]
        momentum = speed_in * (f[0] + f[2] + f[4] + 2 * (f[3] + f[6] + f[7])) / (1 - speed_in)
        f[1] = f[3] + 2 * momentum / 3
        f[5] = f[7] + (f[4] - f[2]) / 2 + momentum / 6
        f[8] = f[6] + (f[2] - f[4]) / 2 + momentum / 6
        populations[:, 1:-1, -1] = populations[:, 1:-1, -2]
        populations[:, 1:-1, -1] += 0.1 * weights[:, 0] * (1 - populations[:, 1:-1, -1].sum(axis=0))
    return dict(velocity=velocity, pressure=pressure, vorticity=vorticity, times=np.linspace(0, duration, intervals + 1), spacing=spacing, warmup=warm * dt, drop=pressure[-1, coordinates[:, 0] == 0].mean(), imbalance=abs(1 - u[:, -1].sum() / profile.sum()))
