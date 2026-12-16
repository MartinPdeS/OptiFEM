"""Experimental mixed edge and nodal Maxwell modes on triangular cross sections."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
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
        one V/m across sampled centroids before power normalization. Fields inside the PML are computational.
    residuals : ndarray, shape (M,)
        Relative backward errors in the mixed eigenproblem.
    wavelength : float
        Vacuum wavelength in meters.
    space : FunctionSpace
        Mesh defining cell order and integration weights.
    physical_cells : ndarray of bool, shape (T,), optional
        Centroids outside absorbing strips. None includes every cell.
    """

    effective_indices: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    residuals: np.ndarray
    wavelength: float
    space: FunctionSpace
    physical_cells: np.ndarray | None = None
    _samples: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def _integration_fields(self, *, include_pml: bool = False):
        """Return flattened quadrature weights (m²) and sampled E and H fields."""
        measures = self.space.measures if include_pml else self.physical_weights
        if self._samples is None:
            return measures, self.electric, self.magnetic
        weights, electric, magnetic = self._samples
        return (weights[:, None] * measures).ravel(), electric, magnetic

    def _transform(self, *, order: np.ndarray, scale: np.ndarray) -> "VectorModes":
        """Apply a mode permutation and complex amplitudes to all field samples."""
        samples = self._samples
        if samples is not None:
            weights, electric, magnetic = samples
            samples = (
                weights,
                electric[..., order] * scale,
                magnetic[..., order] * scale,
            )
        return replace(
            self,
            effective_indices=self.effective_indices[order],
            electric=self.electric[..., order] * scale,
            magnetic=self.magnetic[..., order] * scale,
            residuals=self.residuals[order],
            _samples=samples,
        )

    @property
    def power(self) -> np.ndarray:
        """Return signed axial power in watts including all cells."""
        weights, electric, magnetic = self._integration_fields(include_pml=True)
        return 0.5 * weights @ (electric[:, 0] * magnetic[:, 1].conj() - electric[:, 1] * magnetic[:, 0].conj()).real

    @property
    def physical_weights(self) -> np.ndarray:
        """Return centroid weights in m², shape (T,), zero inside absorbing strips."""
        return self.space.measures if self.physical_cells is None else self.space.measures * self.physical_cells

    @property
    def physical_power(self) -> np.ndarray:
        """Return signed axial power in watts per mode, excluding absorbing strips."""
        weights, electric, magnetic = self._integration_fields()
        return 0.5 * weights @ (electric[:, 0] * magnetic[:, 1].conj() - electric[:, 1] * magnetic[:, 0].conj()).real

    @property
    def effective_area(self) -> np.ndarray:
        """Return electric intensity participation area in m² per mode outside the PML.

        Uses all three electric components at quadrature points, without material weighting.
        """
        weights, electric, _ = self._integration_fields()
        intensity = np.sum(abs(electric) ** 2, axis=1)
        return (weights @ intensity) ** 2 / (weights @ intensity**2)

    @property
    def loss_db_per_m(self) -> np.ndarray:
        """Return total power attenuation in dB/m per mode, including material loss."""
        return 40 * np.pi * self.effective_indices.imag / (self.wavelength * np.log(10))

    def normalized(self, *, power: float = 1.0) -> "VectorModes":
        """Scale both phasors to the same positive physical power per mode.

        Parameters
        ----------
        power : float
            Requested power in watts outside the PML.

        Returns
        -------
        VectorModes
            Rescaled copy. Requires forward power in every mode.
        """
        requested = _real(values=power, name="power")
        measured = self.physical_power
        if requested.ndim or requested <= 0 or np.any(measured <= 0):
            raise ValueError("Normalization requires positive forward and requested power")
        scale = np.sqrt(requested / measured)
        return self._transform(order=np.arange(len(scale)), scale=scale)

    def coupling(self, *, other: "VectorModes") -> np.ndarray:
        """Project other fields onto these modes using the symmetric power overlap.

        Parameters
        ----------
        other : VectorModes
            Incident modes at the same wavelength on the same physical cells.

        Returns
        -------
        ndarray
            Complex dimensionless amplitudes (self modes, incident modes).
            Squared magnitude gives the matched-mode power fraction for lossless
            orthogonal forward modes. Lossy modes may require adjoint fields.
        """
        if self.space is not other.space or self.wavelength != other.wavelength or not np.array_equal(self.physical_weights, other.physical_weights):
            raise ValueError("Coupling requires matching mesh, wavelength and physical region")
        outgoing = self.normalized()
        incident = other.normalized()
        weights, outgoing_e, outgoing_h = outgoing._integration_fields()
        other_weights, incident_e, incident_h = incident._integration_fields()
        if not np.array_equal(weights, other_weights):
            raise ValueError("Coupling requires matching quadrature orders")
        weights = weights[:, None] / 4
        result = np.zeros((len(self.effective_indices), len(other.effective_indices)), dtype=complex)
        for x, y, sign in ((0, 1, 1), (1, 0, -1)):
            result += sign * (outgoing_e[:, x].conj().T @ (weights * incident_h[:, y]) + outgoing_h[:, y].conj().T @ (weights * incident_e[:, x]))
        return result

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


def solve_vector_modes(
    *,
    space: FunctionSpace,
    wavelength: float,
    target_index: complex,
    refractive_index: ArrayLike | None = None,
    permittivity: ArrayLike | None = None,
    count: int = 1,
    order: int = 1,
    pml_thickness: ArrayLike = 0,
    pml_strength: float = 2,
    rtol: float = 1e-8,
    max_iterations: int = 80,
) -> VectorModes:
    """Find modes near a chosen effective index with matched Nédélec and nodal elements.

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
    order : int
        First-family Nédélec degree 1 or 2 with matching nodal degree.
    pml_thickness : float or (2,) array_like
        Interior thickness in meters of a rectangular absorbing strip on each side.
        Use only on a rectangular domain. Zero disables stretching along the corresponding axis.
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
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order not in (1, 2):
        raise ValueError("Expected order 1 or 2")
    thickness = _real(values=pml_thickness, name="pml_thickness")
    if thickness.shape not in ((), (2,)) or np.any(thickness < 0):
        raise ValueError("Expected nonnegative scalar or two PML widths")
    wavelength, pml_strength, rtol = _real(values=[wavelength, pml_strength, rtol], name="controls")
    if not (wavelength > 0 and pml_strength > 0 and 0 < rtol < 1):
        raise ValueError("Invalid wavelength, PML or iteration controls")
    shift = complex(_numeric(values=target_index, name="target_index").item()) ** 2
    k0 = 2 * np.pi / wavelength
    cells = space.cells
    nt = len(cells)
    if permittivity is None:
        index = _coefficient(
            values=refractive_index,
            count=nt,
            name="refractive_index",
            allow_complex=True,
        )
        epsilon = np.repeat(index[:, None] ** 2, 3, axis=1)
    else:
        epsilon = _numeric(values=permittivity, name="permittivity")
        if epsilon.shape not in ((3,), (nt, 3)):
            raise ValueError("Expected three principal permittivities globally or per triangle")
    stretch = np.ones((nt, 2), dtype=complex)
    physical_cells = None
    if np.any(thickness):
        low, high = space.points.min(axis=0), space.points.max(axis=0)
        if np.any(2 * thickness >= high - low) or not np.isclose(space.measures.sum(), np.prod(high - low), atol=0, rtol=1e-10):
            raise ValueError("PML needs a rectangular mesh with a nonempty interior")
        centers = space.points[cells].mean(axis=1)
        distance = np.minimum(high - centers, centers - low)
        physical_cells = np.all(distance >= thickness, axis=1)
        stretch += (
            1j
            * pml_strength
            * np.maximum(
                0,
                1 - np.divide(distance, thickness, out=np.ones_like(distance), where=thickness > 0),
            )
            ** 2
        )
    sx, sy = stretch.T
    mu = np.column_stack((sy / sx, sx / sy, sx * sy))
    eps = epsilon * mu

    # Global low-to-high edge orientation makes tangential traces continuous.
    start, end = np.array([0, 1, 2]), np.array([1, 2, 0])
    pairs = cells[:, :, None].repeat(2, axis=2)
    pairs[:, :, 1] = cells[:, end]
    signs = np.sign(pairs[:, :, 1] - pairs[:, :, 0])
    edges, inverse, incidence = np.unique(
        np.sort(pairs.reshape(-1, 2), axis=1),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    interior = np.ones(len(space.points), dtype=bool)
    interior[edges[incidence == 1]] = False
    edge_numbers = inverse.reshape(nt, 3)
    edge_count = len(edges)
    if order == 1:
        active = np.concatenate((incidence == 2, interior))
        local_numbers = np.column_stack((edge_numbers, cells + edge_count))
        transverse_count = 3
        quadrature = [(point, 1 / 3) for point in (np.ones((3, 3)) + 3 * np.eye(3)) / 6]
    else:
        # Two endpoint traces per edge, two cell bubbles, then P2 nodes.
        offset = 2 * edge_count + 2 * nt
        active = np.concatenate(
            (
                np.repeat(incidence == 2, 2),
                np.ones(2 * nt, dtype=bool),
                interior,
                incidence == 2,
            )
        )
        local_numbers = np.column_stack(
            (
                2 * edge_numbers,
                2 * edge_numbers + 1,
                2 * edge_count + np.arange(2 * nt).reshape(nt, 2),
                offset + cells,
                offset + len(interior) + edge_numbers,
            )
        )
        transverse_count = 8
        # Symmetric degree-four rule, weights normalized to unit area.
        quadrature = []
        for coordinate, weight in (
            (0.445948490915965, 0.223381589678011),
            (0.091576213509771, 0.109951743655322),
        ):
            for vertex in range(3):
                point = np.full(3, coordinate)
                point[vertex] = 1 - 2 * coordinate
                quadrature.append((point, weight))
    dofs = np.where(active, np.cumsum(active) - 1, -1)
    size = int(active.sum())
    if count > size:
        raise ValueError("Too few interior degrees of freedom")
    indices = dofs[local_numbers]
    grad = AffineElements(space=space).gradients / k0
    edge_curl = 2 * signs * (grad[:, start, 0] * grad[:, end, 1] - grad[:, start, 1] * grad[:, end, 0])

    def evaluate_basis(*, bary: np.ndarray):
        """Return transverse shapes, curls, longitudinal shapes and gradients at barycentric coordinates (3,)."""
        whitney = signs[:, :, None] * (bary[start, None] * grad[:, end] - bary[end, None] * grad[:, start])
        if order == 1:
            return whitney, edge_curl, bary, grad
        # Select endpoints by global vertex number, even on reversed edges.
        low = np.where(signs > 0, start, end)
        high = np.where(signs > 0, end, start)
        factors = np.column_stack((low, high, np.broadcast_to([2, 0], (nt, 2))))
        factor_grad = grad[np.arange(nt)[:, None], factors]
        traces = [0, 1, 2, 0, 1, 2, 0, 1]
        vectors = whitney[:, traces]
        curls = bary[factors] * edge_curl[:, traces] + factor_grad[:, :, 0] * vectors[:, :, 1] - factor_grad[:, :, 1] * vectors[:, :, 0]
        nodal = np.concatenate((bary * (2 * bary - 1), 4 * bary[start] * bary[end]))
        gradients = np.concatenate(
            (
                (4 * bary[:, None] - 1) * grad,
                4 * (bary[start, None] * grad[:, end] + bary[end, None] * grad[:, start]),
            ),
            axis=1,
        )
        return bary[factors][:, :, None] * vectors, curls, nodal, gradients

    area = space.measures * k0**2
    a = np.zeros((nt, indices.shape[1], indices.shape[1]), dtype=complex)
    b = np.zeros_like(a)
    for point, weight in quadrature:
        basis, curl, nodal, gradients = evaluate_basis(bary=point)
        mixed = np.concatenate((basis, -gradients), axis=1)
        a[:, :transverse_count, :transverse_count] += weight * ((basis * eps[:, None, :2]) @ basis.transpose(0, 2, 1) - curl[:, :, None] * curl[:, None, :] / mu[:, None, 2, None])
        b += weight * (mixed / mu[:, None, 1::-1]) @ mixed.transpose(0, 2, 1)
        b[:, transverse_count:, transverse_count:] -= weight * eps[:, 2, None, None] * np.outer(nodal, nodal)
    rows = np.broadcast_to(indices[:, :, None], a.shape)
    cols = np.broadcast_to(indices[:, None, :], a.shape)
    valid = (rows >= 0) & (cols >= 0)
    operators = [
        SparseMatrix.from_coo(
            size=size,
            rows=rows[valid],
            columns=cols[valid],
            values=(local * area[:, None, None])[valid],
        )
        for local in (a, b)
    ]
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
        residual = np.linalg.norm(lhs - rhs, axis=0) / np.maximum(
            np.linalg.norm(lhs, axis=0) + np.linalg.norm(rhs, axis=0),
            np.finfo(float).tiny,
        )
        if np.all(residual <= rtol):
            break
    else:
        raise RuntimeError(f"Vector mode iteration did not converge, largest residual {residual.max():.3g}")
    neff = np.sqrt(squared)
    neff = np.where((np.abs(neff.real) < 1e-12) & (neff.imag < 0), -neff, neff)
    local_field = np.vstack((field, np.zeros((1, count))))[indices]
    edge, longitudinal = (
        local_field[:, :transverse_count],
        local_field[:, transverse_count:],
    )

    def reconstruct(*, point: np.ndarray):
        """Evaluate cell phasors of shape (T, 3, M) at one barycentric point."""
        basis, curl, nodal, gradients = evaluate_basis(bary=point)
        transverse = basis.transpose(0, 2, 1) @ edge
        electric = np.concatenate((transverse, 1j * neff * (nodal @ longitudinal)[:, None, :]), axis=1)
        difference = transverse - gradients.transpose(0, 2, 1) @ longitudinal
        magnetic = np.stack(
            (
                -neff * difference[:, 1],
                neff * difference[:, 0],
                -1j * np.einsum("ti,tim->tm", curl, edge),
            ),
            axis=1,
        ) / (376.730313412 * mu[:, :, None])
        return electric, magnetic

    electric, magnetic = reconstruct(point=np.full(3, 1 / 3))
    peak = np.linalg.norm(electric, axis=1).max(axis=0)
    if np.any(peak == 0):
        raise RuntimeError("Unresolved field at element centroids")
    samples = [reconstruct(point=point) for point, _ in quadrature]
    integration = (
        np.array([weight for _, weight in quadrature]),
        np.concatenate([pair[0] for pair in samples]) / peak,
        np.concatenate([pair[1] for pair in samples]) / peak,
    )
    return VectorModes(
        neff,
        electric / peak,
        magnetic / peak,
        residual,
        float(wavelength),
        space,
        physical_cells,
        integration,
    )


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


def sweep_vector_modes(
    *,
    space: FunctionSpace,
    wavelengths: ArrayLike,
    refractive_index: ArrayLike,
    target_index: complex,
    count: int = 1,
    workers: int = 1,
    **options,
) -> list[VectorModes]:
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
        futures = [
            pool.submit(
                solve_vector_modes,
                space=space,
                wavelength=wave,
                refractive_index=materials[i] if materials.ndim == 2 else materials,
                target_index=target_index,
                count=count,
                **options,
            )
            for i, wave in enumerate(grid)
        ]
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
        results[i] = current._transform(order=order, scale=phase)
    return results


def group_index(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> np.ndarray:
    """Calculate dimensionless group indices from tracked propagation phases.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least three increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W, M)
        Tracked indices, with one column per branch.

    Returns
    -------
    ndarray
        Group indices of matching shape. Endpoint differences are one-sided.
    """
    velocity, _ = dispersion(wavelengths=wavelengths, effective_indices=effective_indices)
    return 299792458 / velocity
