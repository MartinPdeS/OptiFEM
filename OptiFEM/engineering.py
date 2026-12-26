"""Parameterized engineering models with physical units and named boundaries."""

import numpy as np
from .space import FunctionSpace
from .meshes import box_mesh, fiber_mesh
from .multiphysics import CurrentSolver, ThermalSolver
from .mechanics import ElasticSolid
from .solvers import solve_modes
from .core.arrays import _real


def layered_box(*, size, shape, layers) -> FunctionSpace:
    """Mesh a box with geometric boundary layers on selected Cartesian walls.

    Size and first interval are in metres. Shape counts nodes. Each entry
    maps a face such as y_min to (count, first interval, growth ratio).
    Unallocated intervals divide the remaining distance uniformly.
    """
    sides = _real(values=size, name="size")
    counts = np.asarray(shape)
    if sides.shape != (3,) or np.any(sides <= 0) or counts.shape != (3,) or counts.dtype.kind not in "iu" or np.any(counts < 2):
        raise ValueError("Use three positive lengths and integer node counts of at least two.")
    if not isinstance(layers, dict) or set(layers) - {a + b for a in "xyz" for b in ("_min", "_max")}:
        raise ValueError("Use named box faces for boundary layers.")
    axes = []
    for axis, length, n in zip("xyz", sides, counts, strict=True):
        widths = []
        for suffix in ("_min", "_max"):
            spec = layers.get(axis + suffix)
            if spec is None:
                widths.append(np.empty(0))
                continue
            count, first, growth = spec
            if type(count) is not int or not 1 <= count < n - 1 or not 0 < first < length or not 1 <= growth < np.inf:
                raise ValueError("Check boundary layer count, first interval and growth ratio.")
            with np.errstate(over="ignore"):
                widths.append(first * np.power(float(growth), np.arange(count)))
        left, right = widths
        remaining = int(n) - 1 - len(left) - len(right)
        gap = length - left.sum() - right.sum()
        if remaining < 1 or gap <= 0:
            raise ValueError("Opposing layers must leave at least one interior interval.")
        locations = np.r_[0, np.cumsum(left), np.linspace(left.sum(), length - right.sum(), remaining + 1)[1:-1], length - np.cumsum(right)[::-1], length]
        if np.any(np.diff(locations) <= 0):
            raise ValueError("Layer spacing is below floating point resolution.")
        axes.append(locations)
    topology = box_mesh(size=sides, shape=counts)
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return FunctionSpace(points=points, cells=topology.cells)


def heated_phase(*, mesh, voltage, conductivity, thermal, expansion, young, poisson, index, thermo_optic, wavelength) -> dict:
    """Compute Joule power, clamped expansion and first-order optical phase.

    The homogeneous x-aligned bar has two isothermal end contacts and an
    x_min mechanical clamp. A uniform mode samples the mean temperature
    rise and the end-face mean axial displacement. SI units throughout.
    The optical model neglects photoelasticity and quadratic perturbations.
    """
    if not np.all(np.isfinite([voltage, conductivity, thermal, expansion, young, poisson, index, thermo_optic, wavelength])) or min(index, wavelength, conductivity, thermal, young) <= 0:
        raise ValueError("Check finite material properties and wavelength.")
    dc = CurrentSolver(mesh=mesh, conductivity=conductivity)
    heat = ThermalSolver(mesh=mesh, conductivity=thermal)
    for face, potential in (("x_min", 0.0), ("x_max", voltage)):
        dc.set_voltage(boundary=face, voltage=potential)
        heat.set_temperature(boundary=face, temperature=0.0)
    current = dc.solve()
    heat.add_joule_heating(current=current)
    field = heat.solve()
    solid = ElasticSolid(space=mesh, young=young, poisson=poisson, clamp="x_min")
    mechanics = solid.solve(temperature_change=field.cell_values, expansion=expansion)
    mask = np.zeros(len(mesh.boundary_facets))
    mask[mesh.face_indices(name="x_max")] = 1
    end = mesh.integral_weights(coefficient=mask, boundary=True)
    elongation = end @ mechanics.displacement[:, 0] / end.sum()
    rise = np.average(field.cell_values, weights=mesh.measures)
    length = np.ptp(mesh.points[:, 0])
    phase = 2 * np.pi * (thermo_optic * length * rise + index * elongation) / wavelength
    return dict(phase=float(phase), elongation=float(elongation), mean=float(rise), power=current.dissipated_power, removed=float(-field.reactions.sum()), temperature=field.temperature, residual=max(field.residual, current.residual))


def fiber_taper(*, positions, radii, wavelength, aperture, cladding, resolution, outer_radius) -> dict:
    """Integrate scalar LP01 excess phase through adiabatic circular sections.

    Positions, radii, outer radius and wavelength are in metres. The
    cladding phase is subtracted before integration. No coupling, loss,
    reflections or polarization evolution are predicted.
    """
    z = _real(values=positions, name="positions")
    a = _real(values=radii, name="radii")
    if z.ndim != 1 or z.size < 2 or a.shape != z.shape or np.any(np.diff(z) <= 0) or np.any(a <= 0) or not np.all(np.isfinite([wavelength, aperture, cladding, outer_radius])) or min(wavelength, aperture, cladding) <= 0 or outer_radius <= max(a):
        raise ValueError("Use increasing positions with matching positive radii inside finite cladding.")
    modes = []
    cells = 0
    for radius in a:
        mesh = fiber_mesh(core_radius=radius, outer_radius=outer_radius, resolution=resolution, order=2)
        core = np.linalg.norm(mesh.points, axis=1)[mesh.cells[:, :3]].max(axis=1) <= radius * (1 + 1e-12)
        indices, _ = solve_modes(space=mesh, wavelength=wavelength, refractive_index=np.where(core, np.hypot(cladding, aperture), cladding))
        modes.append(float(indices[0]))
        cells += len(mesh.cells)
    delta = np.asarray(modes) - cladding
    phase = np.pi / wavelength * ((delta[1:] + delta[:-1]) @ np.diff(z))
    return dict(indices=np.array(modes), phase=float(phase), cells=cells, guided=bool(np.all(delta > 0)))


def lp01_index(*, radius, wavelength, aperture, cladding) -> float:
    """Independent scalar step-index reference for infinite cladding in SI.

    Bracket the LP01 root below the first J0 zero. Integrate the Bessel
    representations by Gauss quadrature. Restricted to 1 <= V <= 4.
    """
    if not np.all(np.isfinite([radius, wavelength, aperture, cladding])) or min(radius, wavelength, aperture, cladding) <= 0:
        raise ValueError("Check positive fibre dimensions and indices.")
    v = 2 * np.pi * radius * aperture / wavelength
    if not 1 <= v <= 4:
        raise ValueError("The LP01 reference requires 1 <= V <= 4.")
    nodes, weights = np.polynomial.legendre.leggauss(64)
    angle = (nodes + 1) * np.pi / 2
    cosh = np.cosh(7 * (nodes + 1))
    low, high = 0.0, min(v, 2.404825557695773)
    for _ in range(50):
        u = (low + high) / 2
        w = np.sqrt(v * v - u * u)
        j0 = weights @ np.cos(u * np.sin(angle))
        j1 = weights @ np.cos(angle - u * np.sin(angle))
        decay = weights * np.exp(-w * cosh)
        if u * j1 / j0 > w * (decay @ cosh) / decay.sum():
            high = u
        else:
            low = u
    return float(np.hypot(cladding, aperture * w / v))


def difference_ports(*, size, epsilon, wavelength) -> np.ndarray:
    """Independent finite-difference transmission for a planar lossless Ez guide.

    Size is (length, width) in metres. Relative permittivity samples have
    shape (nx, ny) including PEC walls, with unit leads. Excite the first
    sine mode from the left. Discrete radiation conditions include all
    evanescent modes. Return transmitted fractions in descending beta order.
    """
    eps = _real(values=epsilon, name="epsilon")
    lengths = _real(values=size, name="size")
    if lengths.shape != (2,) or np.any(lengths <= 0) or eps.ndim != 2 or min(eps.shape) < 4 or np.any(eps <= 0) or not np.all(eps[[0, -1]] == 1) or not 0 < wavelength < np.inf:
        raise ValueError("Check positive dimensions, dielectric samples and air leads.")
    nx, ny = eps.shape
    dx, dy = lengths / (np.asarray(eps.shape) - 1)
    k = 2 * np.pi / wavelength
    j = np.arange(1, ny - 1)
    modes = np.sqrt(2 / (ny - 1)) * np.sin(np.pi * np.outer(j, j) / (ny - 1))
    c = 1 - 0.5 * dx**2 * (k**2 - (2 * np.sin(np.pi * j / (2 * (ny - 1))) / dy) ** 2)
    if c[0] >= 1 or c[0] <= -1 or np.any(np.isclose(c, 1, rtol=0, atol=1e-10)):
        raise ValueError("Resolve the propagating lead away from cutoff.")
    propagating = c < 1
    root = np.empty(len(c), complex)
    root[propagating] = np.exp(1j * np.arccos(c[propagating]))
    root[~propagating] = 1 / (c[~propagating] + np.sqrt(c[~propagating] ** 2 - 1))
    end = (modes * root) @ modes.T
    identity = np.eye(len(c))
    previous = end
    rhs = (root[0] - root[0].conjugate()) * modes[:, 0]
    laplace = (2 + 2 * (dx / dy) ** 2) * identity - (dx / dy) ** 2 * (np.eye(len(c), k=1) + np.eye(len(c), k=-1))
    for i, strip in enumerate(eps):
        diagonal = laplace - np.diag((k * dx) ** 2 * strip[1:-1]) - previous
        if i == nx - 1:
            rhs = np.linalg.solve(diagonal - end, rhs)
        else:
            previous = np.linalg.solve(diagonal, identity)
            rhs = previous @ rhs
    return abs(modes[:, propagating].T @ rhs) ** 2 * root[propagating].imag / root[0].imag


def raster_permittivity(*, mesh, epsilon, shape) -> np.ndarray:
    """Area-sample a P1 triangular material map for an independent FD grid.

    The domain is a rectangle. Four by four subcell samples per dual cell
    resolve material jumps. End columns must lie inside uniform leads.
    """
    eps = _real(values=epsilon, name="epsilon")
    counts = np.asarray(shape)
    if mesh.order != 1 or mesh.points.shape[1] != 2 or eps.shape != (len(mesh.cells),) or min(eps) <= 0 or counts.shape != (2,) or counts.dtype.kind not in "iu" or min(counts) < 4:
        raise ValueError("Check positive triangle permittivities and grid dimensions.")
    points = mesh.points
    span = np.ptp(points, axis=0)
    # Search only within each triangle's bounding box on the fine sample lattice.
    origin = points.min(axis=0)
    axes = []
    for n in counts:
        axis = (np.arange(n)[:, None] + (np.arange(4) + 0.5) / 4 - 0.5).ravel()
        axes.append(np.clip(axis, 0, n - 1))
    u, v = axes
    result = np.full((len(u), len(v)), np.nan)
    for triangle, value in zip((points[mesh.cells] - origin) * (counts - 1) / span, eps, strict=True):
        low, high = triangle.min(axis=0) - 1e-10, triangle.max(axis=0) + 1e-10
        a, b = (slice(np.searchsorted(axis, l), np.searchsorted(axis, h)) for axis, l, h in zip(axes, low, high, strict=True))
        x = u[a, None] - triangle[0, 0]
        y = v[None, b] - triangle[0, 1]
        inverse = np.linalg.inv((triangle[1:] - triangle[0]).T)
        r = inverse[0, 0] * x + inverse[0, 1] * y
        s = inverse[1, 0] * x + inverse[1, 1] * y
        result[a, b][(r >= -1e-10) & (s >= -1e-10) & (r + s <= 1 + 1e-10)] = value
    if not np.isfinite(result).all():
        raise ValueError("The material mesh must cover the entire rectangle.")
    return result.reshape(counts[0], 4, counts[1], 4).mean(axis=(1, 3))
