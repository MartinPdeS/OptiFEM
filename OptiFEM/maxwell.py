"""Experimental mixed edge and nodal Maxwell modes on triangular cross sections."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import numpy as np
from numpy.typing import ArrayLike
from . import _native
from .symmetry import Rotation, CyclicProjection
from .tracking import track_modes
from .space import FunctionSpace, SparseMatrix
from .core.arrays import _magnitude, _coefficient, _numeric, _real, _workers
from .vector_modes import VectorModes
from ._dispersion import dispersion, group_index, chromatic_dispersion, dispersion_slope
from ._native import ConvergenceError

__all__ = ["MaxwellSolver", "VectorModes", "solve_vector_modes", "solve_backward_modes", "sweep_vector_modes", "dispersion", "group_index", "chromatic_dispersion", "dispersion_slope"]


def solve_vector_modes(
    *,
    space: FunctionSpace,
    wavelength: float,
    target_index: complex,
    refractive_index: ArrayLike | None = None,
    permittivity: ArrayLike | None = None,
    count: int = 1,
    order: int = 1,
    bend_radius: float | None = None,
    bend_angle: float = 0,
    pml_thickness: ArrayLike = 0,
    pml_strength: float = 2,
    rtol: float = 1e-8,
    max_iterations: int = 80,
    eigensolver: str = "subspace",
    subspace_size: int | None = None,
    assembly_workers: int = 1,
    symmetry_x=None,
    symmetry_y=None,
    rotation: Rotation | None = None,
    iteration_callback=None,
) -> VectorModes:
    """Find modes near a chosen effective index with matched Nédélec and nodal elements.

    Parameters
    ----------
    space : FunctionSpace
        Linear or quadratic triangles in meters, perfect electric conductor exterior.
    wavelength : float
        Positive vacuum wavelength in meters.
    target_index : complex
        Shift for inverse iteration. Avoid shifting exactly onto an eigenvalue.
    refractive_index : complex or array_like, optional
        Scalar or (T,) cell indices. Positive imaginary part denotes loss.
    permittivity : array_like, optional
        Relative diagonal permittivity (3,) or (T, 3), or a full complex
        tensor (3, 3) or (T, 3, 3) in Cartesian order. With exactly three
        triangles, use (3, 3, 3) for tensors or unequal cell diagonals.
    rotation : Rotation, optional
        Cyclic phase class on a fitted sector with matching radial sides.
    symmetry_x, symmetry_y : str, optional
        "electric" or "magnetic" mirror on the corresponding minimum face
        of an already reduced mesh. Omit the PML on that face.
    count : int
        Number of modes nearest the shift in squared index for diagonal
        input or signed index for full tensor input.
    order : int
        First-family Nédélec degree 1, 2 or 3 with matching nodal degree.
    bend_radius : float, optional
        Constant bend radius in meters at the bounding-box center. None is straight.
    bend_angle : float
        Direction of increasing radius from +x towards +y in radians.
    pml_thickness : float or (2,) array_like
        Interior thickness in meters of a rectangular absorbing strip on each side.
        Use only on a rectangular domain. Zero disables stretching along the corresponding axis.
    pml_strength : float
        Positive dimensionless peak imaginary stretch with quadratic grading.
    rtol : float
        Relative eigenpair residual tolerance.
    max_iterations : int
        Maximum subspace iterations or Arnoldi restart cycles.
    eigensolver : str
        "subspace" for block inverse iteration or "arnoldi" for optional SciPy ARPACK.
    subspace_size : int, optional
        Number of search vectors. Larger bases can resolve clusters at higher memory cost.
    assembly_workers : int
        Upper bound on native threads per assembly, from 1 to 64.
        Independent of the number of concurrent sweep cases.
    iteration_callback : callable, optional
        Receive keyword arguments iteration (one-based) and residual
        (maximum relative backward error) for each subspace step.
        Arnoldi exposes only its final residual via the return value.

    Returns
    -------
    VectorModes
        Cell fields including longitudinal components. Finite box and absorber
        modes may occur. Check mesh, domain and PML convergence independently.
    """
    return MaxwellSolver(space=space, order=order, symmetry_x=symmetry_x, symmetry_y=symmetry_y, rotation=rotation).solve(
        wavelength=wavelength,
        target_index=target_index,
        refractive_index=refractive_index,
        permittivity=permittivity,
        count=count,
        bend_radius=bend_radius,
        bend_angle=bend_angle,
        pml_thickness=pml_thickness,
        pml_strength=pml_strength,
        rtol=rtol,
        max_iterations=max_iterations,
        eigensolver=eigensolver,
        subspace_size=subspace_size,
        assembly_workers=assembly_workers,
        iteration_callback=iteration_callback,
    )


@dataclass(frozen=True, kw_only=True, eq=False)
class MaxwellSolver:
    """Reusable native topology, gradients and quadrature for one mesh.

    Parameters
    ----------
    space : FunctionSpace
        Linear or quadratic triangular mesh in meters. Assembly and factorization are per solve.
    order : int
        Matched Nédélec and nodal degree, one to three.
    rotation : Rotation, optional
        Cyclic phase class on a fitted sector with matching radial sides.
    symmetry_x, symmetry_y : str, optional
        Electric or magnetic mirror at the minimum x or y boundary.
    """

    space: FunctionSpace
    supported_orders = (1, 2, 3)
    order: int = 1
    symmetry_x: str | None = None
    symmetry_y: str | None = None
    rotation: Rotation | None = None

    def __post_init__(self):
        """Validate element degree before constructing the native plan."""
        if isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer)) or self.order not in self.supported_orders:
            raise ValueError("Expected order 1, 2 or 3")
        mirrors = (self.symmetry_x, self.symmetry_y)
        for axis, mirror in enumerate(mirrors):
            if mirror not in (None, "electric", "magnetic"):
                raise ValueError("Choose electric or magnetic symmetry")
            coordinates = self.space.points[:, axis]
            if mirror and np.sum(coordinates == coordinates.min()) < 2:
                raise ValueError("Mirror requires a planar minimum face")
        seam = []
        if self.rotation is not None:
            if any(mirrors) or not isinstance(self.rotation, Rotation):
                raise ValueError("Use Rotation without mirror planes")
            seam = self.rotation.seam(space=self.space)
        object.__setattr__(self, "_plan", _native.MaxwellPlan(self.space._space, int(self.order), self.symmetry_x == "magnetic", self.symmetry_y == "magnetic", seam))

    def _sequence(self, *, cases, workers, warm_start):
        """Keep sweep state local so concurrent callers never share seeds."""
        workers = _workers(workers=workers)
        if warm_start:
            if workers != 1:
                raise ValueError("Warm starts require workers=1")
            recycle = []
            return [self.solve(**case, _recycle=recycle) for case in cases]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(self.solve, **case) for case in cases]
            return [future.result() for future in futures]

    def solve(
        self,
        *,
        wavelength: float,
        target_index: complex,
        refractive_index: ArrayLike | None = None,
        permittivity: ArrayLike | None = None,
        count: int = 1,
        bend_radius: float | None = None,
        bend_angle: float = 0,
        pml_thickness: ArrayLike = 0,
        pml_strength: float = 2,
        rtol: float = 1e-8,
        max_iterations: int = 80,
        eigensolver: str = "subspace",
        subspace_size: int | None = None,
        assembly_workers: int = 1,
        iteration_callback=None,
        _recycle=None,
    ) -> VectorModes:
        """Solve on the cached mesh with the material and iteration options of solve_vector_modes."""
        space = self.space
        assembly_workers = _workers(workers=assembly_workers)
        if (refractive_index is None) == (permittivity is None):
            raise ValueError("Specify exactly one material representation")
        for number in (count, max_iterations):
            if isinstance(number, bool) or not isinstance(number, (int, np.integer)) or number < 1:
                raise ValueError("Positive integer mode and iteration counts required")
        thickness = _real(values=_magnitude(pml_thickness, "m"), name="pml_thickness")
        if thickness.shape not in ((), (2,)) or np.any(thickness < 0):
            raise ValueError("Expected nonnegative scalar or two PML widths")
        wavelength, pml_strength, rtol = _real(
            values=[
                _magnitude(wavelength, "m"),
                _magnitude(pml_strength, "dimensionless"),
                _magnitude(rtol, "dimensionless"),
            ],
            name="controls",
        )
        if not (wavelength > 0 and pml_strength > 0 and 0 < rtol < 1):
            raise ValueError("Invalid wavelength, PML or iteration controls")
        target = complex(_numeric(values=_magnitude(target_index, "dimensionless"), name="target_index").item())
        k0 = 2 * np.pi / wavelength
        cells = space.cells
        nt = len(cells)
        tensor = False
        if permittivity is None:
            index = _coefficient(
                values=_magnitude(refractive_index, "dimensionless"),
                count=nt,
                name="refractive_index",
                allow_complex=True,
            )
            epsilon = np.repeat(index[:, None] ** 2, 3, axis=1)
        else:
            epsilon = _numeric(values=_magnitude(permittivity, "dimensionless"), name="permittivity")
            if nt == 3 and epsilon.shape == (3, 3):
                raise ValueError("Ambiguous permittivity on three triangles. Supply (3,) for a uniform diagonal or (3, 3, 3) for per-cell tensors.")
            if epsilon.shape not in ((3,), (nt, 3)):
                if epsilon.shape not in ((3, 3), (nt, 3, 3)):
                    raise ValueError("Expected diagonal or full relative permittivity globally or per triangle")
                tensor = True
                epsilon = np.broadcast_to(epsilon, (nt, 3, 3))
        compatible = bend_radius is None and np.all(np.abs(epsilon.imag) < 1e-12)
        if tensor:
            compatible = compatible and np.allclose(epsilon, epsilon.swapaxes(-1, -2), rtol=0, atol=1e-12) and not np.any(epsilon[:, :2, 2])
        shift = target if tensor else target**2
        if self.rotation is not None and (bend_radius is not None or np.any(thickness)):
            raise ValueError("Cyclic sectors require straight guides without rectangular PML")
        physical_cells = None
        low, high = space.points.min(axis=0), space.points.max(axis=0)
        mirror = np.array([self.symmetry_x is not None, self.symmetry_y is not None])
        origin = np.where(mirror, low, (low + high) / 2)
        angle = _real(values=_magnitude(bend_angle, "rad"), name="bend_angle")
        if angle.ndim:
            raise ValueError("Expected a scalar bend angle in radians")
        metric = 1.0
        if bend_radius is not None:
            radius = _real(values=_magnitude(bend_radius, "m"), name="bend_radius")
            if radius.ndim or radius <= 0:
                raise ValueError("Expected a positive bend radius")
            curvature = np.array([np.cos(angle), np.sin(angle)]) / radius
            if np.any(abs(curvature[mirror]) * radius > 1e-12):
                raise ValueError("Bend curvature breaks the requested mirror symmetry")
            if (high - low) @ abs(curvature) >= 2:
                raise ValueError("The bend axis must lie outside the bounding box")
        if bend_radius is not None or np.any(thickness):
            # Sample the axial scale factor at the centroid and every assembly point.
            locations = np.einsum("qi,tij->qtj", self._plan.interpolation, space.points[cells]).reshape(-1, 2)
            shape = (3, 3) if tensor else (3,)
            epsilon = np.broadcast_to(epsilon, (len(locations) // nt, nt, *shape)).reshape(-1, *shape)

        stretch = np.ones((len(locations) if bend_radius is not None or np.any(thickness) else nt, 2), dtype=complex)
        if np.any(thickness):
            if np.any(np.where(mirror, 1, 2) * thickness >= high - low) or not np.isclose(space.measures.sum(), np.prod(high - low), atol=0, rtol=1e-10):
                raise ValueError("PML needs a rectangular mesh with a nonempty interior")
            distance = np.where(mirror, high - locations, np.minimum(high - locations, locations - low))
            physical_cells = np.all(distance[:nt] >= thickness, axis=1)
            fraction = np.maximum(0, 1 - np.divide(distance, thickness, out=np.ones_like(distance), where=thickness > 0))
            stretch += 1j * pml_strength * fraction**2
            if bend_radius is not None:
                # The radial metric uses the integral of the quadratic PML stretch.
                locations = locations + 1j * np.sign(locations - origin) * pml_strength * thickness * fraction**3 / 3
        if bend_radius is not None:
            metric = 1 + (locations - origin) @ curvature
        sx, sy = stretch.T
        mu = np.column_stack((sy * metric / sx, sx * metric / sy, sx * sy / metric))
        size = self._plan.size
        if tensor:
            # det(J) J^-1 epsilon J^-T for diagonal stretch J.
            scales = np.column_stack((sx, sy, np.broadcast_to(metric, sx.shape)))
            eps = (epsilon * mu[:, :, None] * scales[:, :, None] / scales[:, None, :]).reshape(-1, 9)
            transverse = np.asarray(self._plan.transverse_indices, dtype=int)
            size += len(transverse)
        else:
            eps = epsilon * mu
        projection = None
        if self.rotation is not None:
            projection = CyclicProjection(plan=self._plan, rotation=self.rotation, tensor=tensor)
            size = projection.size
        if count > size:
            raise ValueError("Too few interior degrees of freedom")
        if eigensolver not in ("subspace", "arnoldi"):
            raise ValueError("Choose subspace or arnoldi")
        minimum = count + (2 if eigensolver == "arnoldi" else 0)
        width = min(size, max(20 if eigensolver == "arnoldi" else 10, count * 2 + 4)) if subspace_size is None else subspace_size
        if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or not minimum <= width <= size:
            raise ValueError(f"Search dimension must be between {minimum} and {size}")
        assemble = self._plan.tensor if tensor else self._plan.assemble
        left, right = (SparseMatrix(operator=matrix) for matrix in assemble(k0, eps, mu, assembly_workers))
        if projection is not None:
            left, right = projection.reduce(matrix=left), projection.reduce(matrix=right)
        try:
            factors = (left - right * shift).factorize()
        except RuntimeError as error:
            raise ConvergenceError(f"Cannot factor the shifted mode system at index {target}. Try a nearby target.") from error

        def backward_error(*, field, eigenvalues):
            """Measure relative residuals against the original generalized eigenproblem."""
            lhs = left @ field
            rhs = (right @ field) * eigenvalues
            residual = np.linalg.norm(lhs - rhs, axis=0) / np.maximum(
                np.linalg.norm(lhs, axis=0) + np.linalg.norm(rhs, axis=0),
                np.finfo(float).tiny,
            )
            return residual

        iterations = None
        residual_history = []
        recycled = 0
        if _recycle:
            seed = _recycle[0]
            recycled = seed.shape[1]
        if eigensolver == "arnoldi":
            from scipy.sparse.linalg import LinearOperator, eigs

            operator = LinearOperator((size, size), matvec=lambda vector: factors.solve(rhs=right @ vector), dtype=np.complex128)
            rng = np.random.default_rng(42)
            values, field = eigs(operator, k=count, ncv=width, which="LM", tol=rtol * 0.01, maxiter=max_iterations, v0=seed.sum(axis=1) if recycled else rng.normal(size=size) + 1j * rng.normal(size=size))
            selection = np.argsort(-abs(values))
            eigenvalues = shift + 1 / values[selection]
            field = field[:, selection]
            residual = backward_error(field=field, eigenvalues=eigenvalues)
            if not np.all(residual <= rtol):
                raise ConvergenceError(f"Arnoldi residual exceeds tolerance: {residual.max():.3g}")
        else:
            rng = np.random.default_rng(42)
            q = rng.normal(size=(size, width)) + 1j * rng.normal(size=(size, width))
            if recycled:
                q[:, :recycled] = seed
            action = factors.solve(rhs=right @ q)
            for iterations in range(1, max_iterations + 1):
                q = np.linalg.qr(action)[0]
                action = factors.solve(rhs=right @ q)
                values, vectors = np.linalg.eig(q.conj().T @ action)
                selected = np.argsort(-np.abs(values))[:count]
                if np.any(np.abs(values[selected]) < np.finfo(float).tiny):
                    raise ConvergenceError("Singular projected eigenproblem")
                eigenvalues = shift + 1 / values[selected]
                field = q @ vectors[:, selected]
                residual = backward_error(field=field, eigenvalues=eigenvalues)
                residual_history.append(float(residual.max()))
                if iteration_callback is not None:
                    iteration_callback(iteration=iterations, residual=residual_history[-1])
                if np.all(residual <= rtol):
                    break
            else:
                raise ConvergenceError(f"Vector mode iteration did not converge, largest residual {residual.max():.3g}")
        if _recycle is not None:
            _recycle[:] = [field.copy()]
        if projection is not None:
            field = projection.phase[:, None] * field[projection.indices]
        if tensor:
            neff = eigenvalues
            if np.any(abs(neff) < 1e-12):
                raise RuntimeError("Cannot reconstruct a tensor mode at cutoff")
            field = field[: self._plan.size].copy()
            longitudinal = np.ones(self._plan.size, dtype=bool)
            longitudinal[transverse] = False
            field[longitudinal] /= 1j * neff
        else:
            neff = np.sqrt(eigenvalues)
            neff = np.where((np.abs(neff.real) < 1e-12) & (neff.imag < 0), -neff, neff)
        electric, magnetic = (values.reshape(-1, 3, count) for values in self._plan.fields(k0, mu, neff, field))
        if bend_radius is not None:
            # Convert covariant axial components back to physical phasors.
            electric[:, 2] /= metric[:, None]
            magnetic[:, 2] /= metric[:, None]
        peak = np.linalg.norm(electric[:nt], axis=1).max(axis=0)
        if np.any(peak == 0):
            raise RuntimeError("Unresolved field at element centroids")
        electric /= peak
        magnetic /= peak
        integration = (self._plan.cell_weights if space.order == 2 else self._plan.weights, electric[nt:], magnetic[nt:])
        return VectorModes(
            neff,
            electric[:nt],
            magnetic[:nt],
            residual,
            float(wavelength),
            space,
            physical_cells,
            integration,
            _interpolation=self._plan.interpolation[1:],
            iterations=iterations,
            residual_history=tuple(residual_history) or (float(residual.max()),),
            system_size=int(size),
            recycled_vectors=recycled,
            _eme_compatible=bool(compatible),
            _boundaries=(self.symmetry_x, self.symmetry_y, self.rotation),
        )


def solve_backward_modes(*, space: FunctionSpace, wavelength: float, target_index: complex, refractive_index=None, permittivity=None, **options) -> VectorModes:
    """Solve the transposed guide for backward reciprocity tests.

    Pass the original forward material and forward index target. The returned
    indices are signed for exp(i beta z - i omega t). Power is negative for
    ordinary backward waves. Use these fields with decompose_lossy, without
    applying forward power normalization. Reuse the forward order and PML.

    Reflection across z changes the signs of the xz and yz tensor blocks.
    Solve with R epsilon.T R, then transform the polar E and axial H vectors
    back to the original coordinates. Loss is retained without conjugation.
    Axial reversal leaves the diagonal bend metric unchanged. Cyclic
    test fields use the inverse phase for a single-valued flux pairing.
    """
    rotation = options.get("rotation")
    if isinstance(rotation, Rotation):
        options["rotation"] = Rotation(sectors=rotation.sectors, harmonic=-int(rotation.harmonic))
    reflection = np.array([1.0, 1.0, -1.0])
    if permittivity is not None:
        eps = _numeric(values=_magnitude(permittivity, "dimensionless"), name="permittivity")
        if eps.shape in ((3, 3), (len(space.cells), 3, 3)):
            permittivity = reflection[:, None] * eps.swapaxes(-1, -2) * reflection
    modes = solve_vector_modes(space=space, wavelength=wavelength, target_index=target_index, refractive_index=refractive_index, permittivity=permittivity, **options)
    weights, electric, magnetic = modes._samples
    signs = reflection[:, None]
    return replace(modes, effective_indices=-modes.effective_indices, electric=modes.electric * signs, magnetic=-modes.magnetic * signs, _samples=(weights, electric * signs, -magnetic * signs), _eme_compatible=False)


def solve_adjoint_modes(*, space: FunctionSpace, wavelength: float, target_index: complex, refractive_index=None, permittivity=None, **options) -> VectorModes:
    """Hermitian dual from time reversal of the reciprocal backward solution.

    Signed indices are conjugated back to the forward direction. These fields
    use the conjugated coordinate stretch. Use solve_backward_modes for
    unconjugated Lorentz projections. The adjoint need not be passive.
    """
    left = solve_backward_modes(space=space, wavelength=wavelength, target_index=target_index, refractive_index=refractive_index, permittivity=permittivity, **options)
    weights, e, h = left._samples
    return replace(left, effective_indices=-left.effective_indices.conj(), electric=left.electric.conj(), magnetic=-left.magnetic.conj(), _samples=(weights, e.conj(), -h.conj()), _boundaries=(*left._boundaries[:2], options.get("rotation")))


def sweep_vector_modes(
    *,
    space: FunctionSpace,
    wavelengths: ArrayLike,
    refractive_index: ArrayLike | None = None,
    permittivity: ArrayLike | None = None,
    warm_start: bool = False,
    target_index: complex,
    count: int = 1,
    workers: int = 1,
    degeneracy_tolerance: float = 1e-8,
    minimum_overlap: float = 0,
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
    permittivity : array_like, optional
        Fixed permittivity or full (W,T,3,3) tensors instead of indices.
    warm_start : bool
        Reuse the preceding eigenspace sequentially with workers=1.
    target_index : complex
        Common shift for all wavelengths.
    count : int
        Number of branches to retain.
    workers : int
        Concurrent wavelength solves. Each needs its own LU factors.
    degeneracy_tolerance : float
        Index separation for comparing degenerate groups.
    minimum_overlap : float
        Minimum acceptable tracking confidence.
    **options
        PML and convergence controls for solve_vector_modes.

    Returns
    -------
    list of VectorModes
        In wavelength order with maximum total overlap pairing and phase alignment.
        Degenerate modes can rotate and branches outside the search window can
        be lost. Inspect successive overlaps before differentiating.
    """
    grid = _real(values=_magnitude(wavelengths, "m"), name="wavelengths")
    if grid.ndim != 1 or grid.size == 0 or grid.min() <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("Expected increasing positive wavelengths")
    if (refractive_index is None) == (permittivity is None):
        raise ValueError("Specify exactly one material representation")
    key = "permittivity" if refractive_index is None else "refractive_index"
    materials = _numeric(
        values=_magnitude(
            permittivity if refractive_index is None else refractive_index,
            "dimensionless",
        ),
        name=key,
    )
    if refractive_index is not None and materials.shape not in (
        (),
        (len(space.cells),),
        (len(grid), len(space.cells)),
    ):
        raise ValueError("Invalid material table shape")
    varying = materials.ndim == (4 if refractive_index is None else 2)
    if varying and len(materials) != len(grid):
        raise ValueError("Expected one material table per wavelength")
    solver = MaxwellSolver(space=space, order=options.pop("order", 1), symmetry_x=options.pop("symmetry_x", None), symmetry_y=options.pop("symmetry_y", None), rotation=options.pop("rotation", None))
    cases = [dict(wavelength=wave, target_index=target_index, count=count, **{key: materials[i] if varying else materials}, **options) for i, wave in enumerate(grid)]
    results = solver._sequence(cases=cases, workers=workers, warm_start=warm_start)
    return track_modes(results=results, degeneracy_tolerance=degeneracy_tolerance, minimum_overlap=minimum_overlap)
