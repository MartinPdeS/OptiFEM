"""Experimental mixed edge and nodal Maxwell modes on triangular cross sections."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from .forms import AffineElements
from .space import FunctionSpace, SparseMatrix, _coefficient, _numeric, _real, _workers


@dataclass(frozen=True)
class VectorModes:
    """Forward modes for exp(i beta z - i omega t).

    Attributes
    ----------
    effective_indices : ndarray, shape (M,)
        Complex beta divided by the vacuum wavenumber.
    electric, magnetic : ndarray, shape (T, 3, M)
        Cell centroid phasors in V/m and A/m. Electric peak magnitude is
        one V/m across sampled centroids. Fields inside the PML are computational.
    residuals : ndarray, shape (M,)
        Relative backward errors in the mixed eigenproblem.
    wavelength : float
        Vacuum wavelength in meters.
    space : FunctionSpace
        Mesh defining cell order and integration weights.
    """

    effective_indices: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    residuals: np.ndarray
    wavelength: float
    space: FunctionSpace

    @property
    def power(self) -> np.ndarray:
        """Return signed axial power in watts by centroid quadrature, including all cells."""
        return 0.5 * self.space.measures @ (self.electric[:, 0] * self.magnetic[:, 1].conj() - self.electric[:, 1] * self.magnetic[:, 0].conj()).real

    def overlap(self, *, other: "VectorModes") -> np.ndarray:
        """Compare electric fields on a fixed mesh by normalized inner products.

        Parameters
        ----------
        other : VectorModes
            Second calculation on the same space.

        Returns
        -------
        ndarray
            Complex overlap matrix with self modes in rows. This centroid
            metric is for tracking, not a power coupling coefficient.
        """
        if self.space is not other.space:
            raise ValueError("Mode tracking requires the same mesh")
        weight = np.sqrt(self.space.measures)[:, None, None]
        fields = []
        for modes in (self, other):
            data = (modes.electric * weight).reshape(-1, len(modes.effective_indices))
            fields.append(data / np.linalg.norm(data, axis=0))
        return fields[0].conj().T @ fields[1]


def solve_vector_modes(*, space: FunctionSpace, wavelength: float, target_index: complex, refractive_index: ArrayLike | None = None, permittivity: ArrayLike | None = None, count: int = 1, pml_thickness: float = 0, pml_strength: float = 2, rtol: float = 1e-8, max_iterations: int = 80) -> VectorModes:
    """Find modes near a chosen effective index with mixed Nédélec and P1 elements.

    Parameters
    ----------
    space : FunctionSpace
        First-order triangles in meters, perfect electric conductor exterior.
    wavelength : float
        Positive vacuum wavelength in meters.
    target_index : complex
        Shift for inverse iteration. Avoid shifting exactly onto an eigenvalue.
    refractive_index : complex or array_like, optional
        Scalar or (T,) cell indices. Positive imaginary part denotes loss.
    permittivity : array_like, optional
        Relative diagonal permittivity (3,) or (T, 3), instead of refractive index.
    count : int
        Number of modes nearest the shift in squared index.
    pml_thickness : float
        Interior thickness in meters of a rectangular absorbing strip on each side.
        Use only on a rectangular domain. Zero disables coordinate stretching.
    pml_strength : float
        Positive dimensionless peak imaginary stretch with quadratic grading.
    rtol : float
        Relative eigenpair residual tolerance.
    max_iterations : int
        Maximum subspace iterations.

    Returns
    -------
    VectorModes
        Cell fields including longitudinal components. Finite box and absorber
        modes may occur. Check mesh, domain and PML convergence independently.
    """
    if space.points.shape[1] != 2 or space.order != 1:
        raise ValueError("Vector modes require linear triangles")
    if (refractive_index is None) == (permittivity is None):
        raise ValueError("Specify exactly one material representation")
    for number in (count, max_iterations):
        if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or number < 1:
            raise ValueError("Positive integer mode and iteration counts required")
    wavelength, pml_thickness, pml_strength, rtol = _real(values=[wavelength, pml_thickness, pml_strength, rtol], name="controls")
    if not (wavelength > 0 and pml_thickness >= 0 and pml_strength > 0 and 0 < rtol < 1):
        raise ValueError("Invalid wavelength, PML or iteration controls")
    shift = complex(_numeric(values=target_index, name="target_index").item()) ** 2
    k0 = 2 * np.pi / wavelength
    cells = space.cells
    nt = len(cells)
    if permittivity is None:
        index = _coefficient(values=refractive_index, count=nt, name="refractive_index", allow_complex=True)
        epsilon = np.repeat(index[:, None] ** 2, 3, axis=1)
    else:
        epsilon = _numeric(values=permittivity, name="permittivity")
        if epsilon.shape not in ((3,), (nt, 3)):
            raise ValueError("Expected three principal permittivities globally or per triangle")
    stretch = np.ones((nt, 2), dtype=complex)
    if pml_thickness:
        low, high = space.points.min(axis=0), space.points.max(axis=0)
        if np.any(2 * pml_thickness >= high - low) or not np.isclose(space.measures.sum(), np.prod(high - low), atol=0, rtol=1e-10):
            raise ValueError("PML needs a rectangular mesh with a nonempty interior")
        centers = space.points[cells].mean(axis=1)
        distance = np.minimum(high - centers, centers - low)
        stretch += 1j * pml_strength * np.maximum(0, 1 - distance / pml_thickness) ** 2
    sx, sy = stretch.T
    mu = np.column_stack((sy / sx, sx / sy, sx * sy))
    eps = epsilon * mu

    # Global low-to-high edge orientation makes tangential traces continuous.
    start, end = np.array([0, 1, 2]), np.array([1, 2, 0])
    pairs = cells[:, :, None].repeat(2, axis=2)
    pairs[:, :, 1] = cells[:, end]
    signs = np.sign(pairs[:, :, 1] - pairs[:, :, 0])
    edges, inverse, incidence = np.unique(np.sort(pairs.reshape(-1, 2), axis=1), axis=0, return_inverse=True, return_counts=True)
    interior = np.ones(len(space.points), dtype=bool)
    interior[edges[incidence == 1]] = False
    active = np.concatenate((incidence == 2, interior))
    dofs = np.where(active, np.cumsum(active) - 1, -1)
    size = int(active.sum())
    if count > size:
        raise ValueError("Too few interior degrees of freedom")
    indices = dofs[np.column_stack((inverse.reshape(nt, 3), cells + len(edges)))]
    # Coordinates are scaled by k0. The sixth-order local pencil acts on
    # the three transverse edge coefficients and u = Ez / (i n_eff).
    grad = AffineElements(space=space).gradients / k0
    curl = 2 * signs * (grad[:, start, 0] * grad[:, end, 1] - grad[:, start, 1] * grad[:, end, 0])
    area = space.measures * k0**2
    a = np.zeros((nt, 6, 6), dtype=complex)
    b = np.zeros_like(a)
    a[:, :3, :3] = -curl[:, :, None] * curl[:, None, :] / mu[:, None, 2, None]
    for bary in (np.ones((3, 3)) + 3 * np.eye(3)) / 6:
        basis = signs[:, :, None] * (bary[start, None] * grad[:, end] - bary[end, None] * grad[:, start])
        mixed = np.concatenate((basis, -grad), axis=1)
        a[:, :3, :3] += (basis * eps[:, None, :2]) @ basis.transpose(0, 2, 1) / 3
        b += (mixed / mu[:, None, 1::-1]) @ mixed.transpose(0, 2, 1) / 3
        b[:, 3:, 3:] -= eps[:, 2, None, None] * np.outer(bary, bary) / 3
    rows = np.broadcast_to(indices[:, :, None], a.shape)
    cols = np.broadcast_to(indices[:, None, :], a.shape)
    valid = (rows >= 0) & (cols >= 0)
    operators = [SparseMatrix.from_coo(size=size, rows=rows[valid], columns=cols[valid], values=(local * area[:, None, None])[valid]) for local in (a, b)]
    left, right = operators
    factors = (left - right * shift).factorize()
    width = min(size, max(10, count * 2 + 4))
    rng = np.random.default_rng(42)
    q = rng.normal(size=(size, width)) + 1j * rng.normal(size=(size, width))
    action = factors.solve(rhs=right @ q)
    for _ in range(max_iterations):
        q = np.linalg.qr(action)[0]
        action = factors.solve(rhs=right @ q)
        values, vectors = np.linalg.eig(q.conj().T @ action)
        selected = np.argsort(-np.abs(values))[:count]
        if np.any(np.abs(values[selected]) < np.finfo(float).tiny):
            raise RuntimeError("Singular projected eigenproblem")
        squared = shift + 1 / values[selected]
        field = q @ vectors[:, selected]
        lhs = left @ field
        rhs = (right @ field) * squared
        residual = np.linalg.norm(lhs - rhs, axis=0) / np.maximum(np.linalg.norm(lhs, axis=0) + np.linalg.norm(rhs, axis=0), np.finfo(float).tiny)
        if np.all(residual <= rtol):
            break
    else:
        raise RuntimeError(f"Vector mode iteration did not converge, largest residual {residual.max():.3g}")
    neff = np.sqrt(squared)
    neff = np.where((np.abs(neff.real) < 1e-12) & (neff.imag < 0), -neff, neff)
    local_field = np.vstack((field, np.zeros((1, count))))[indices]
    edge, longitudinal = local_field[:, :3], local_field[:, 3:]
    centroid_basis = signs[:, :, None] * (grad[:, end] - grad[:, start]) / 3
    transverse = centroid_basis.transpose(0, 2, 1) @ edge
    electric = np.concatenate((transverse, 1j * neff * longitudinal.mean(axis=1, keepdims=True)), axis=1)
    difference = transverse - grad.transpose(0, 2, 1) @ longitudinal
    magnetic = np.stack((-neff * difference[:, 1], neff * difference[:, 0], -1j * np.einsum("ti,tim->tm", curl, edge)), axis=1) / (376.730313412 * mu[:, :, None])
    peak = np.linalg.norm(electric, axis=1).max(axis=0)
    if np.any(peak == 0):
        raise RuntimeError("Unresolved field at element centroids")
    return VectorModes(neff, electric / peak, magnetic / peak, residual, float(wavelength), space)


def dispersion(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Estimate group velocity and group velocity dispersion of tracked branches.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least three increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W, M)
        Tracked effective indices. Only the real propagation phase is used.

    Returns
    -------
    velocity, beta2 : ndarray
        Group velocity in m/s and second frequency derivative in s²/m.
        Endpoint estimates are one-sided. Check wavelength-grid convergence.
    """
    grid = _real(values=wavelengths, name="wavelengths")
    indices = _numeric(values=effective_indices, name="effective_indices")
    if grid.ndim != 1 or grid.size < 3 or grid.min() <= 0 or np.any(np.diff(grid) <= 0) or indices.ndim not in (1, 2) or indices.shape[0] != len(grid):
        raise ValueError("Expected increasing positive wavelengths and matching modes")
    omega = 2 * np.pi * 299792458 / grid
    beta = 2 * np.pi * indices.real / (grid if indices.ndim == 1 else grid[:, None])
    slope = np.gradient(beta, omega, axis=0, edge_order=2)
    return 1 / slope, np.gradient(slope, omega, axis=0, edge_order=2)


def sweep_vector_modes(*, space: FunctionSpace, wavelengths: ArrayLike, refractive_index: ArrayLike, target_index: complex, count: int = 1, workers: int = 1, **options) -> list[VectorModes]:
    """Solve independent wavelengths and align successive modes by electric overlap.

    Parameters
    ----------
    space : FunctionSpace
        Fixed triangular mesh.
    wavelengths : array_like
        Increasing vacuum wavelengths in meters.
    refractive_index : array_like
        Scalar, (T,) cell indices or (W, T) dispersive material table.
    target_index : complex
        Common shift for all wavelengths.
    count : int
        Number of branches to retain.
    workers : int
        Concurrent wavelength solves. Each needs its own LU factors.
    **options
        PML and convergence controls for solve_vector_modes.

    Returns
    -------
    list of VectorModes
        In wavelength order with greedy one-to-one pairing and phase alignment.
        Degenerate modes can rotate and branches outside the search window can
        be lost. Inspect successive overlaps before differentiating.
    """
    grid = _real(values=wavelengths, name="wavelengths")
    if grid.ndim != 1 or grid.size == 0 or grid.min() <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("Expected increasing positive wavelengths")
    materials = _numeric(values=refractive_index, name="refractive_index")
    if materials.shape not in ((), (len(space.cells),), (len(grid), len(space.cells))):
        raise ValueError("Invalid material table shape")
    with ThreadPoolExecutor(max_workers=_workers(workers=workers)) as pool:
        futures = [pool.submit(solve_vector_modes, space=space, wavelength=wave, refractive_index=materials[i] if materials.ndim == 2 else materials, target_index=target_index, count=count, **options) for i, wave in enumerate(grid)]
        results = [future.result() for future in futures]
    for i in range(1, len(results)):
        current = results[i]
        overlap = results[i - 1].overlap(other=current)
        scores = np.abs(overlap)
        order = np.empty(count, dtype=int)
        for _ in range(count):
            row, col = np.unravel_index(scores.argmax(), scores.shape)
            order[row] = col
            scores[row, :] = scores[:, col] = -1
        phase = np.exp(-1j * np.angle(overlap[np.arange(count), order]))
        results[i] = VectorModes(current.effective_indices[order], current.electric[..., order] * phase, current.magnetic[..., order] * phase, current.residuals[order], current.wavelength, space)
    return results
