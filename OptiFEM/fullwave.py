"""Driven three-dimensional Maxwell elements for a rectangular TEM fixture."""

from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from importlib.util import find_spec
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from .space import FunctionSpace
from .core.arrays import _magnitude, _workers, _real
from . import _native
from ._edge_system import assemble_elements, solve_edges


@dataclass(frozen=True)
class Scattering3D:
    """Peak phasors and fundamental port amplitudes for unit incident Ey.

    Attributes
    ----------
    electric, magnetic : ndarray, shape (T, 3), or None for port-only sweeps
        Complex centroid E (V/m) and H (A/m) for each tetrahedron.
        Absorber cells contain transformed computational fields.
    s11, s21 : complex
        Reflected and transmitted TEM electric amplitudes at the reference planes.
    residual : float
        Relative Euclidean residual on unconstrained edges.
    unknowns : int
        Number of free edge integrals.
    solver, iterations : str, int
        Solver used and GMRES inner step count, including any fallback.
    residual_history : tuple of float
        Initial and recomputed relative residuals after each restart or solve.
    """

    electric: np.ndarray | None
    magnetic: np.ndarray | None
    s11: complex
    s21: complex
    residual: float
    unknowns: int
    solver: str = "direct"
    iterations: int = 0
    residual_history: tuple[float, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def port_power(self):
        """Return outgoing fundamental power divided by incident power."""
        return float(abs(self.s11) ** 2 + abs(self.s21) ** 2)


class MaxwellGeometry:
    """Cache Whitney blocks for repeated port sweeps on a moving mesh.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear tetrahedra with fixed vertex numbering, in metres.
    workers : int
        Threads for native cell integration.

    Attributes
    ----------
    updated_cells : int
        Number of tetrahedra integrated by the last update.
    """

    def __init__(self, *, mesh: FunctionSpace, workers: int = 1):
        self._lock = RLock()
        self._workers = _workers(workers=workers)
        if mesh.cells.shape[1] != 4 or mesh.points.shape[1] != 3:
            raise ValueError("Provide linear tetrahedra.")
        self._mesh = mesh
        self._edges, self._ids = _native.tetra_edges(mesh.cells)
        count = len(mesh.cells)
        self._gradient = np.empty((count, 4, 3))
        self._curl = np.empty((count, 6, 6))
        self._mass = np.empty_like(self._curl)
        self._integrate(mesh=mesh, rows=np.arange(count))

    def _integrate(self, *, mesh, rows):
        """Refresh unsigned, frequency-independent blocks after validation."""
        xyz = mesh.points[mesh.cells[rows]]
        inverse = np.linalg.inv(xyz[:, 1:] - xyz[:, :1])
        grad = np.concatenate([-inverse.sum(axis=2, keepdims=True), inverse], axis=2).transpose(0, 2, 1)
        count = len(rows)
        weights = np.broadcast_to(mesh.measures[rows, None], (count, 3))
        zeros = np.zeros_like(weights)
        arguments = (np.zeros((count, 4)), np.zeros(3), (1 - 1 / np.sqrt(5)) / 4 + np.eye(4) / np.sqrt(5), np.full(4, 0.25), 1, self._workers)
        curl, _ = _native.maxwell_elements(grad.reshape(count, 12), weights, zeros, *arguments)
        mass, _ = _native.maxwell_elements(grad.reshape(count, 12), zeros, weights, *arguments)
        self._gradient[rows] = grad
        self._curl[rows] = curl.real.reshape(-1, 6, 6)
        self._mass[rows] = mass.real.reshape(-1, 6, 6)
        self.updated_cells = count

    def update(self, *, mesh: FunctionSpace) -> None:
        """Reintegrate cells touching moved vertices. Remeshing requires a new plan."""
        with self._lock:
            if mesh.points.shape != self._mesh.points.shape or not np.array_equal(mesh.cells, self._mesh.cells):
                raise ValueError("Connectivity changed. Prepare a new MaxwellGeometry.")
            moved = np.any(mesh.points != self._mesh.points, axis=1)
            rows = np.flatnonzero(moved[mesh.cells].any(axis=1))
            if len(rows):
                self._integrate(mesh=mesh, rows=rows)
            else:
                self.updated_cells = 0
            self._mesh = mesh

    def sweep(self, *, wavelengths, **options) -> tuple[Scattering3D, ...]:
        """Run sweep_maxwell_3d on the current geometry with its usual options."""
        with self._lock:
            return sweep_maxwell_3d(mesh=self._mesh, wavelengths=wavelengths, geometry=self, **options)


def plan_tem_solver(*, mesh: FunctionSpace) -> str:
    """Choose the automatic rectangular guide strategy before assembly.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear tetrahedra in metres with propagation along z.

    Returns
    -------
    str
        Auxiliary GMRES or LU on narrow layered meshes, matrix-free GMRES
        on other large guides, or auto for the small free-edge system.
    """
    cells = mesh.cells
    if cells.shape[1] != 4 or mesh.points.shape[1] != 3:
        raise ValueError("Use linear tetrahedra for a TEM guide.")
    # Bound separator size and total fill before allowing direct LU.
    # Check connectivity since equal layer populations alone do not ensure locality.
    if 8000 <= len(cells) <= 40000:
        depth = mesh.points[:, 2]
        planes, counts = np.unique(depth, return_counts=True)
        if len(planes) >= 32 and counts.max() <= 100 and counts.min() == counts.max():
            layers = np.searchsorted(planes, depth)
            if np.ptp(layers[cells], axis=1).max() == 1:
                return "auxiliary" if find_spec("scipy") is not None else "direct"
    return "matrix_free" if len(cells) > 16000 else "auto"


def solve_maxwell_3d(
    *,
    mesh: FunctionSpace,
    workers: int = 1,
    solver: str = "auto",
    rtol: float = 1e-8,
    max_iterations: int = 2400,
    restart: int = 140,
    wavelength: float,
    permittivity=1.0,
    port_index: float = 1.0,
    pml_depth: float = 0.0,
) -> Scattering3D:
    """Solve the driven curl-curl equation with first-kind tetrahedral edge elements.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear tetrahedra filling an axis-aligned box in meters. The y faces
        are PEC and the x faces PMC. Excitation travels along +z with exp(-iωt).
    workers : int
        Maximum native assembly and sparse product threads, from 1 to 64.
    solver : str
        "auxiliary" uses optional SciPy for first-order edge GMRES with
        nodal gradient and vector corrections. Other choices follow.
        "direct" for sparse LU, "iterative" for vertex-patch GMRES,
        "matrix_free" for element-by-element GMRES without global assembly,
        "fgmres" for flexible two-sweep preconditioning or
        "auto" uses plan_tem_solver. For small guides the final choice is
        LU below 10,000 free unknowns and vertex-patch GMRES above.
    rtol : float
        Required relative linear residual, independent of mesh error.
    max_iterations : int
        Maximum GMRES inner iterations.
    restart : int
        Maximum Arnoldi basis size per cycle. Flexible GMRES also stores
        the preconditioned directions.
    wavelength : float
        Vacuum wavelength in meters.
    permittivity : complex or array_like, shape (T,)
        Isotropic relative permittivity, with nonnegative imaginary part.
    port_index : float
        Positive real refractive index at both ports. Provide uniform leads.
    pml_depth : float
        Thickness in meters of the optional output PML inside the box.
        Its entrance must be a complete mesh plane. Zero uses an impedance
        termination. The input always uses a local TEM impedance condition.

    Returns
    -------
    Scattering3D
        Driven fields and single-mode projections. Higher propagating modes
        are excluded from reported powers.
    """
    wavelength = _magnitude(wavelength, "m")
    permittivity = _magnitude(permittivity, "dimensionless")
    port_index = _magnitude(port_index, "dimensionless")
    pml_depth = _magnitude(pml_depth, "m")
    return _port_solutions(mesh=mesh, wavelengths=np.array([wavelength]), permittivity=permittivity, port_index=port_index, pml_depth=pml_depth, workers=workers, solver=solver, rtol=rtol, max_iterations=max_iterations, restart=restart)[0]


def sweep_maxwell_3d(
    *,
    mesh: FunctionSpace,
    wavelengths,
    permittivity=1.0,
    port_index: float = 1.0,
    workers: int = 1,
    solver: str = "auto",
    rtol: float = 1e-8,
    max_iterations: int = 2400,
    restart: int = 140,
    field_directory: str | Path | None = None,
    jobs: int = 1,
    ports_only: bool = False,
    krylov_bytes: int | None = None,
    geometry: MaxwellGeometry | None = None,
) -> tuple[Scattering3D, ...]:
    """Reuse a TEM fixture across vacuum wavelengths.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear tetrahedra in a rectangular box with impedance ports along z.
    wavelengths : array_like, shape (N,)
        Positive vacuum wavelengths in meters, in the requested order.
    permittivity : complex, array_like or callable
        Passive relative permittivity, scalar or (T,). A callable receives
        each vacuum wavelength in metres as a positional argument and
        returns the corresponding scalar or cell array.
    port_index : float
        Real refractive index in both uniform leads.
    workers : int
        Native threads per frequency. Keep jobs times workers at most 64.
    jobs : int
        Concurrent frequencies. A callable permittivity must be thread safe
        with jobs greater than one. Results retain input order.
    geometry : MaxwellGeometry, optional
        Prepared blocks for this exact mesh. Prefer geometry.sweep().
    solver : str
        "auxiliary" uses optional SciPy for first-order edge GMRES with
        nodal gradient and vector corrections. Other choices follow.
        "auto", "direct", "iterative", "matrix_free" or "fgmres" as in solve_maxwell_3d.
    rtol : float
        Required relative linear residual.
    max_iterations, restart : int
        Total Krylov steps per wavelength and maximum steps per cycle.
    ports_only : bool
        Skip reconstruction and storage of E and H in a spectral scan.
    krylov_bytes : int, optional
        Combined byte limit for complex Krylov basis and Hessenberg arrays
        across concurrent frequencies. Requires matrix_free, iterative or
        fgmres. Excludes local blocks, factors, preconditioners and scratch.
    field_directory : str or Path, optional
        New directory for read-only, memory-mapped electric and magnetic
        arrays. Each completed wavelength writes one NumPy file in SI units,
        shape (2, T, 3), in input order. Existing paths are never replaced.

    Returns
    -------
    tuple of Scattering3D
        One result per wavelength, including centroid fields. The curl,
        dielectric and port blocks are reused. Factorizations are independent.
        For a frequency-dependent PML, call solve_maxwell_3d
        separately at each wavelength.
    """
    wavelengths = _magnitude(wavelengths, "m")
    permittivity = _magnitude(permittivity, "dimensionless")
    port_index = _magnitude(port_index, "dimensionless")
    if _workers(workers=jobs) * _workers(workers=workers) > 64:
        raise ValueError("Use at most 64 total workers.")
    settings = dict(
        ports_only=ports_only,
        krylov_bytes=krylov_bytes,
        jobs=jobs,
        geometry=geometry,
        field_directory=field_directory,
        mesh=mesh,
        wavelengths=wavelengths,
        permittivity=permittivity,
        port_index=port_index,
        pml_depth=0.0,
        workers=workers,
        solver=solver,
        rtol=rtol,
        max_iterations=max_iterations,
        restart=restart,
    )
    if geometry is None:
        return _port_solutions(**settings)
    with geometry._lock:
        if mesh is not geometry._mesh:
            raise ValueError("Update the prepared geometry before solving.")
        return _port_solutions(**settings)


def _port_solutions(*, mesh, wavelengths, permittivity, port_index, pml_depth, workers, field_directory=None, jobs=1, geometry=None, ports_only=False, krylov_bytes=None, incident_port=0, **options):
    """Return port fields using shared geometry and frequency-independent blocks."""
    workers = _workers(workers=workers)
    wavelengths = _real(values=wavelengths, name="wavelengths")
    if wavelengths.ndim != 1 or not wavelengths.size or np.any(wavelengths <= 0):
        raise ValueError("Provide a nonempty vector of positive wavelengths in meters.")
    if type(ports_only) is not bool or (ports_only and field_directory is not None):
        raise ValueError("Port-only mode cannot write field arrays.")
    points, cells = mesh.points, mesh.cells
    if points.shape[1] != 3 or cells.shape[1] != 4:
        raise ValueError("Use linear tetrahedra for the edge solver.")
    sizes = np.ptp(points, axis=0)
    if not np.isfinite([port_index, pml_depth]).all() or port_index <= 0 or not 0 <= pml_depth < sizes[2]:
        raise ValueError("Check wavelength, port index and absorber depth.")

    def dielectric(wavelength):
        """Check passivity at every requested wavelength."""
        value = permittivity(float(wavelength)) if callable(permittivity) else permittivity
        data = np.broadcast_to(np.asarray(value, dtype=complex), (len(cells),))
        if not np.isfinite(data).all() or np.any(data.imag < 0):
            raise ValueError("Use finite passive permittivity.")
        return data

    eps = dielectric(wavelengths[0])
    xyz = points[cells]
    z = xyz[:, :, 2]
    base = points.min(axis=0)
    end = points.max(axis=0)
    plane = end[2] - pml_depth
    tol = sizes.min() * 1e-8
    if np.any((z.min(axis=1) < plane - tol) & (z.max(axis=1) > plane + tol)):
        raise ValueError("Align the output reference plane with mesh faces.")
    if pml_depth and np.any(abs(eps[z.mean(axis=1) > plane] - port_index**2) > 1e-10):
        raise ValueError("Fill the output absorber with the port material.")

    # Orient the six local Whitney forms by ascending global vertex ID.
    a, b = np.triu_indices(4, 1)
    sign = np.where(cells[:, a] < cells[:, b], 1, -1)
    if geometry is None:
        edges, ids = _native.tetra_edges(cells)
        inverse = np.linalg.inv(xyz[:, 1:] - xyz[:, :1])
        grad = np.concatenate([-inverse.sum(axis=2, keepdims=True), inverse], axis=2).transpose(0, 2, 1)
        del inverse
    else:
        edges, ids, grad = geometry._edges, geometry._ids, geometry._gradient
    curl = None if ports_only else 2 * np.cross(grad[:, a], grad[:, b]) * sign[:, :, None]
    identity = np.eye(4)
    centroid_basis = None if ports_only else (grad[:, b] - grad[:, a]) * (sign[:, :, None] * 0.25)
    stretch = np.ones(len(cells), complex)
    if pml_depth:
        beta = 2 * np.pi * port_index / wavelengths[0]
        depth = np.maximum(0, (z.mean(axis=1) - plane) / pml_depth)
        stretch += 1j * 12 * depth**2 / (beta * pml_depth)
    # Diagonal transformation optics tensors for dz' = stretch dz.
    weight = np.stack([stretch, stretch, 1 / stretch], axis=1)
    # Four symmetric points integrate the quadratic Whitney mass exactly.
    coordinates = (1 - 1 / np.sqrt(5)) / 4 + np.eye(4) / np.sqrt(5)
    orientation = sign[:, :, None] * sign[:, None, :]
    if geometry is not None:
        stiffness = geometry._curl * orientation
        mass = geometry._mass * orientation
    elif len(wavelengths) == 1:
        single, _ = assemble_elements(gradients=grad, metric=weight, measures=mesh.measures, reaction=(2 * np.pi / wavelengths[0]) ** 2 * eps, source=np.zeros((len(cells), 4)), polarization=np.zeros(3), coordinates=coordinates, weights=np.full(4, 0.25), order=1, workers=workers)
        single *= orientation
    else:
        # Assemble K and the signed dielectric mass separately to avoid
        # subtracting nearly equal curl matrices on small SI meshes.
        arguments = (np.zeros((len(cells), 4)), np.zeros(3), coordinates, np.full(4, 0.25), 1, workers)
        zeros = np.zeros_like(weight)
        stiffness, _ = _native.maxwell_elements(grad.reshape(-1, 12), mesh.measures[:, None] / weight, zeros, *arguments)
        mass, _ = _native.maxwell_elements(grad.reshape(-1, 12), zeros, (mesh.measures if callable(permittivity) else mesh.measures * eps)[:, None] * weight, *arguments)
        stiffness = stiffness.reshape(-1, 6, 6) * orientation
        mass = mass.reshape(-1, 6, 6) * orientation
    traces = []
    ports = []
    for level in (base[2], plane):
        face = np.abs(z - level) < tol
        take = (face.sum(axis=1) == 3) & (z.mean(axis=1) < plane)
        rows = np.flatnonzero(take)
        vertices = np.nonzero(face[take])[1].reshape(-1, 3)
        tri = xyz[rows[:, None], vertices]
        area = np.abs(np.linalg.det(tri[:, 1:, :2] - tri[:, :1, :2])) / 2
        if not np.isclose(area.sum(), sizes[0] * sizes[1], rtol=1e-7, atol=0):
            raise ValueError("Missing or incomplete rectangular port.")
        # Only the two ports need basis values at vertices.
        vertex = identity[vertices]
        trace = (vertex[:, :, a, None] * grad[rows, None][:, :, b, :2] - vertex[:, :, b, None] * grad[rows, None][:, :, a, :2]) * sign[rows, None, :, None]
        summed = trace.sum(axis=1)
        proj = np.zeros(len(edges))
        np.add.at(proj, ids[take], area[:, None] * summed[:, :, 1] / 3)
        ports.append(proj)
        if level == base[2] or not pml_depth:
            face_mass = np.einsum("tfid,tfjd->tij", trace, trace) + summed @ summed.transpose(0, 2, 1)
            traces.append((rows, area[:, None, None] * face_mass / 12))
    fixed = np.zeros(len(edges), bool)
    for axis, level in [(1, base[1]), (1, end[1])] + ([(2, end[2])] if pml_depth else []):
        fixed |= (np.abs(points[edges, axis] - level) < tol).all(axis=1)
    free = ~fixed
    mapping = np.full(len(edges), -1)
    mapping[free] = np.arange(free.sum())
    dofs = mapping[ids]
    del xyz, z, grad, orientation, sign, weight, stretch
    unknowns = int(free.sum())
    if options["solver"] == "auto":
        options["solver"] = plan_tem_solver(mesh=mesh)
    if options["solver"] in ("mpi", "mpi_cuda") and (jobs != 1 or field_directory is not None):
        raise ValueError("MPI sweeps require one frequency at a time and rank-local output handling")
    if len(wavelengths) > 1 and options["solver"] not in ("auxiliary", "mpi", "mpi_cuda") and unknowns:
        options["pattern"] = _native.EdgePattern(dofs, unknowns, workers, options["solver"] != "matrix_free")
    if krylov_bytes is not None:
        if type(krylov_bytes) is not int or krylov_bytes < 1 or options["solver"] not in ("matrix_free", "iterative", "fgmres"):
            raise ValueError("Specify a positive Krylov budget and an explicit native iterative solver.")
        limit = krylov_bytes // min(jobs, len(wavelengths)) // 16
        columns = 2 if options["solver"] == "fgmres" else 1
        if any(type(options[key]) is not int or options[key] < 1 for key in ("restart", "max_iterations")):
            raise ValueError("Positive iteration limits required.")
        low, high = 0, min(options["restart"], options["max_iterations"], unknowns)
        while low < high:
            steps = (low + high + 1) // 2
            if unknowns * (columns * steps + 1) + steps * (steps + 1) <= limit:
                low = steps
            else:
                high = steps - 1
        if not low:
            raise ValueError("Krylov budget too small for even one step. Reduce concurrent jobs.")
        options["restart"] = low
    if field_directory is not None:
        field_directory = Path(field_directory)
        field_directory.mkdir(parents=True, exist_ok=False)

    def solve_frequency(number):
        """Each task owns its system, Krylov workspace and output file."""
        wavelength = wavelengths[number]
        k = 2 * np.pi / wavelength
        beta = k * port_index
        if geometry is not None or len(wavelengths) > 1:
            coefficient = dielectric(wavelength) if number and callable(permittivity) else eps
            scale = (k**2 * coefficient)[:, None, None] if geometry is not None or callable(permittivity) else k**2
            local = scale * mass
            local += stiffness
        else:
            local = single
        for rows, trace_mass in traces:
            local[rows] -= 1j * beta * trace_mass
        rhs = -2j * beta * ports[incident_port][free]
        solution = np.zeros(len(edges), complex)
        solution[free], history, iterations, method = solve_edges(points=points, local=local, rhs=rhs, cells=cells, dofs=dofs, workers=workers, **options)
        field = magnetic = None
        if not ports_only:
            values = solution[ids]
            field = np.einsum("ti,tij->tj", values, centroid_basis)
            magnetic = np.einsum("ti,tij->tj", values, curl) / (1j * k * 376.730313668)
        reflection, transmission = [complex(v @ solution / (sizes[0] * sizes[1])) for v in (ports[incident_port], ports[1 - incident_port])]
        if field_directory is not None:
            path = field_directory / f"fields-{number:06d}.npy"
            storage = np.lib.format.open_memmap(path, mode="w+", dtype=field.dtype, shape=(2, *field.shape))
            storage[0], storage[1] = field, magnetic
            storage.flush()
            del storage
            fields = np.load(path, mmap_mode="r")
            field, magnetic = fields[0], fields[1]
        power = abs(reflection - 1) ** 2 + abs(transmission) ** 2
        if not np.isfinite([power, history[-1]]).all() or history[-1] > options["rtol"]:
            raise RuntimeError(f"Unverified Maxwell solve at {wavelength:g} m, residual {history[-1]:g}.")
        warnings = []
        if wavelength <= 2 * port_index * max(sizes[:2]):
            warnings.append("Higher modes may propagate. The reported powers include only the fundamental mode.")
        if power > 1 + max(1e-6, 10 * options["rtol"]):
            warnings.append("Outgoing fundamental power exceeds the passive input. Check port media and refine the mesh.")
        return Scattering3D(field, magnetic, reflection - 1, transmission, history[-1], unknowns, method, iterations, tuple(history), tuple(warnings))

    if jobs == 1 or len(wavelengths) == 1:
        return tuple(map(solve_frequency, range(len(wavelengths))))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return tuple(pool.map(solve_frequency, range(len(wavelengths))))


@dataclass(frozen=True)
class TEMNetwork:
    """Bidirectional unit-Ey responses in identical lossless leads."""

    forward: Scattering3D
    reverse: Scattering3D

    @property
    def scattering(self):
        """Return the complex 2×2 S matrix, outgoing rows and incident columns."""
        return np.array([[self.forward.s11, self.reverse.s21], [self.forward.s21, self.reverse.s11]])

    def excite(self, *, amplitudes):
        """Superpose coherent inputs at the two physical reference planes.

        Parameters
        ----------
        amplitudes : array_like, shape (2,)
            Complex peak Ey in V/m at the lower and upper z faces.

        Returns
        -------
        tuple of ndarray
            Outgoing TEM amplitudes (2,) in V/m, centroid electric (T,3)
            in V/m and magnetic (T,3) in A/m. Higher modes are excluded
            from port amplitudes, including above cutoff.
        """
        values = np.asarray(amplitudes, dtype=complex)
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("Provide two finite complex port amplitudes.")
        first, second = values
        return (self.scattering @ values, first * self.forward.electric + second * self.reverse.electric, first * self.forward.magnetic + second * self.reverse.magnetic)


def solve_tem_network(*, mesh, wavelength, permittivity=1.0, port_index=1.0, workers=1, solver="auto", rtol=1e-8, max_iterations=2400, restart=140) -> TEMNetwork:
    """Solve independent excitations at both ends of a matched rectangular guide.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear tetrahedra in metres with PEC y and PMC x walls.
    wavelength : float
        Vacuum wavelength in metres.
    permittivity : complex or array_like, shape (T,)
        Passive relative permittivity, uniform in the two leads.
    port_index : float
        Common lossless lead index.
    workers, solver, rtol, max_iterations, restart : optional
        Linear solver controls as in solve_maxwell_3d.

    Returns
    -------
    TEMNetwork
        Two independently solved columns, without assuming reciprocity.
        Use below higher-mode cutoff. Both ends are matched, without PML.
    """
    wavelength = _magnitude(wavelength, "m")
    permittivity = _magnitude(permittivity, "dimensionless")
    port_index = _magnitude(port_index, "dimensionless")
    settings = dict(mesh=mesh, wavelengths=np.array([wavelength]), permittivity=permittivity, port_index=port_index, pml_depth=0.0, workers=workers, solver=solver, rtol=rtol, max_iterations=max_iterations, restart=restart)
    forward, reverse = (_port_solutions(incident_port=side, **settings)[0] for side in (0, 1))
    return TEMNetwork(forward=forward, reverse=reverse)
