"""Driven three-dimensional Maxwell elements for a rectangular TEM fixture."""

from dataclasses import dataclass
import numpy as np
from .space import FunctionSpace
from ._edge_system import assemble_elements, solve_edges


@dataclass(frozen=True)
class Scattering3D:
    """Peak phasors and fundamental port amplitudes for unit incident Ey.

    Attributes
    ----------
    electric, magnetic : ndarray, shape (T, 3)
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
    """

    electric: np.ndarray
    magnetic: np.ndarray
    s11: complex
    s21: complex
    residual: float
    unknowns: int
    solver: str = "direct"
    iterations: int = 0


def solve_maxwell_3d(
    *,
    mesh: FunctionSpace,
    workers: int = 1,
    solver: str = "auto",
    rtol: float = 1e-8,
    max_iterations: int = 2400,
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
        Number of native assembly threads, from 1 to 64.
    solver : str
        "direct" for sparse LU, "iterative" for vertex-patch GMRES or
        "auto" for GMRES from 10,000 free unknowns and LU below.
    rtol : float
        Required relative linear residual, independent of mesh error.
    max_iterations : int
        Maximum GMRES inner iterations.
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
        are excluded from reported powers. Requires SciPy.
    """
    try:
        from scipy.sparse import coo_matrix
    except ImportError as error:
        raise RuntimeError("3D Maxwell requires SciPy. Install OptiFEM[scipy].") from error

    points, cells = mesh.points, mesh.cells
    if points.shape[1] != 3 or cells.shape[1] != 4:
        raise ValueError("Use linear tetrahedra for the edge solver.")
    sizes = np.ptp(points, axis=0)
    if not np.isfinite([wavelength, port_index, pml_depth]).all() or wavelength <= 0 or port_index <= 0 or not 0 <= pml_depth < sizes[2]:
        raise ValueError("Check wavelength, port index and absorber depth.")
    eps = np.broadcast_to(np.asarray(permittivity, dtype=complex), (len(cells),))
    if not np.isfinite(eps).all() or np.any(eps.imag < 0):
        raise ValueError("Use finite passive permittivity.")
    k = 2 * np.pi / wavelength
    beta = k * port_index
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
    pairs = cells[:, np.stack([a, b], axis=1)]
    sign = np.where(pairs[:, :, 0] < pairs[:, :, 1], 1, -1)
    edges, indices = np.unique(np.sort(pairs, axis=2).reshape(-1, 2), axis=0, return_inverse=True)
    ids = indices.reshape(-1, 6)
    inverse = np.linalg.inv(xyz[:, 1:] - xyz[:, :1])
    grad = np.concatenate([-inverse.sum(axis=2, keepdims=True), inverse], axis=2).transpose(0, 2, 1)
    curl = 2 * np.cross(grad[:, a], grad[:, b]) * sign[:, :, None]
    identity = np.eye(4)
    shape = (identity[:, a, None] * grad[:, None, b, :] - identity[:, b, None] * grad[:, None, a, :]) * sign[:, None, :, None]
    stretch = np.ones(len(cells), complex)
    if pml_depth:
        depth = np.maximum(0, (z.mean(axis=1) - plane) / pml_depth)
        stretch += 1j * 12 * depth**2 / (beta * pml_depth)
    # Diagonal transformation optics tensors for dz' = stretch dz.
    weight = np.stack([stretch, stretch, 1 / stretch], axis=1)
    # Four symmetric points integrate the quadratic Whitney mass exactly.
    coordinates = (1 - 1 / np.sqrt(5)) / 4 + np.eye(4) / np.sqrt(5)
    local, _ = assemble_elements(gradients=grad, metric=weight, measures=mesh.measures, reaction=k * k * eps, source=np.zeros((len(cells), 4)), polarization=np.zeros(3), coordinates=coordinates, weights=np.full(4, 0.25), order=1, workers=workers)
    local *= sign[:, :, None] * sign[:, None, :]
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
        trace = shape[rows[:, None], vertices, :, :2]
        summed = trace.sum(axis=1)
        proj = np.zeros(len(edges))
        np.add.at(proj, ids[take], area[:, None] * summed[:, :, 1] / 3)
        ports.append(proj)
        if level == base[2] or not pml_depth:
            face_mass = np.einsum("tfid,tfjd->tij", trace, trace) + summed @ summed.transpose(0, 2, 1)
            local[take] -= 1j * beta * area[:, None, None] * face_mass / 12
    fixed = np.zeros(len(edges), bool)
    for axis, level in [(1, base[1]), (1, end[1])] + ([(2, end[2])] if pml_depth else []):
        fixed |= (np.abs(points[edges, axis] - level) < tol).all(axis=1)
    free = ~fixed
    matrix = coo_matrix(
        (
            local.ravel(),
            (np.repeat(ids, 6, axis=1).ravel(), np.tile(ids, (1, 6)).ravel()),
        ),
        shape=(len(edges),) * 2,
    ).tocsc()[free][:, free]
    rhs = -2j * beta * ports[0][free]
    solution = np.zeros(len(edges), complex)
    mapping = np.full(len(edges), -1)
    mapping[free] = np.arange(free.sum())
    solution[free], residual, method, iterations = solve_edges(matrix=matrix, rhs=rhs, cells=cells, dofs=mapping[ids], solver=solver, rtol=rtol, max_iterations=max_iterations)
    field = np.einsum("ti,tij->tj", solution[ids], shape.mean(axis=1))
    magnetic = np.einsum("ti,tij->tj", solution[ids], curl) / (1j * k * 376.730313668)
    reflection, transmission = [complex(v @ solution / (sizes[0] * sizes[1])) for v in ports]
    return Scattering3D(field, magnetic, reflection - 1, transmission, float(residual), int(free.sum()), method, iterations)
