"""Experimental mixed edge and nodal Maxwell modes on triangular cross sections."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import numpy as np
from numpy.typing import ArrayLike
from . import _native
from .symmetry import Rotation, CyclicProjection
from .tracking import track_modes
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
    tracking_confidence : ndarray of float, shape (M,), optional
        Branch or subspace overlap with the preceding tracked sample.
    region_names : tuple of str
        Region names in label order.
    iterations, recycled_vectors : int
        Subspace steps (None for Arnoldi) and previous vectors used as seeds.
    residual_history : tuple of float
        Maximum relative backward error per subspace step, final value only for Arnoldi.
    system_size : int
        Number of unknowns after applying boundary and symmetry constraints.
    cell_labels : ndarray of int, shape (T,)
        Material region index of each triangle.
    """

    effective_indices: np.ndarray
    electric: np.ndarray
    magnetic: np.ndarray
    residuals: np.ndarray
    wavelength: float
    space: FunctionSpace
    physical_cells: np.ndarray | None = None
    _samples: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    tracking_confidence: np.ndarray | None = None
    _interpolation: np.ndarray | None = None
    region_names: tuple[str, ...] = ()
    cell_labels: np.ndarray | None = None
    iterations: int | None = None
    recycled_vectors: int = 0
    _eme_compatible: bool = True
    _boundaries: tuple = ()
    residual_history: tuple[float, ...] = ()
    system_size: int = 0

    def __post_init__(self):
        """Use the native partition for solves without explicit waveguide regions."""
        if self.cell_labels is None:
            object.__setattr__(self, "region_names", self.space.region_names or ("background",))
            object.__setattr__(self, "cell_labels", self.space.cell_labels)

    def plot(self, *, component: str = "intensity", mode: int = 0, part: str = "magnitude", show_edges: bool = False, log_scale: bool = False):
        """Return a Plotly field explorer for a zero-based mode and component.

        Choose Ex, Ey, Ez, Hx, Hy, Hz, intensity, poynting or polarization.
        Phasor parts are magnitude, real, imaginary or phase (radians).
        The optional logarithmic scale shows absolute values.
        """
        from .plotting import vector_figure

        return vector_figure(modes=self, component=component, mode=mode, part=part, show_edges=show_edges, log_scale=log_scale)

    def _integration_fields(self, *, include_pml: bool = False):
        """Return flattened quadrature weights (m²) and sampled E and H fields."""
        measures = self.space.measures if include_pml else self.physical_weights
        if self._samples is None:
            return measures, self.electric, self.magnetic
        weights, electric, magnetic = self._samples
        return ((weights[:, None] if weights.ndim == 1 else weights) * measures).ravel(), electric, magnetic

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
            tracking_confidence=None if self.tracking_confidence is None else self.tracking_confidence[order],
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

    def _sample_points(self) -> np.ndarray:
        """Return physical quadrature positions in meters, shape (Q*T, 2)."""
        nodes = self.space.points[self.space.cells]
        if self._samples is None:
            if self.space.order == 1:
                return nodes.mean(axis=1)
            return (4 * nodes[:, 3:].sum(axis=1) - nodes[:, :3].sum(axis=1)) / 9
        if self._interpolation is None:
            raise ValueError("Missing geometry interpolation for field samples")
        return np.einsum("qi,tij->qtj", self._interpolation, nodes).reshape(-1, 2)

    @property
    def mode_field_diameters(self) -> np.ndarray:
        """Return x and y second-moment diameters in meters, shape (M, 2).

        Each diameter is four standard deviations of total electric intensity
        about its own centroid. Axes follow the mesh and exclude the PML.
        """
        weights, electric, _ = self._integration_fields()
        points = self._sample_points()
        intensity = weights[:, None] * np.sum(abs(electric) ** 2, axis=1)
        totals = intensity.sum(axis=0)
        if np.any(totals <= 0):
            raise ValueError("Mode diameter requires nonzero physical intensity")
        intensity /= totals
        centers = intensity.T @ points
        return 4 * np.sqrt(np.array([density @ ((points - center) ** 2) for center, density in zip(centers, intensity.T)]))

    @property
    def mode_field_diameter(self) -> np.ndarray:
        """Return the RMS of the two second-moment diameters in meters per mode."""
        return np.sqrt(np.mean(self.mode_field_diameters**2, axis=1))

    @property
    def numerical_aperture(self) -> np.ndarray:
        """Estimate dimensionless paraxial Gaussian NA as 2λ/(π MFD) per mode.

        This estimates beam divergence for near-Gaussian fields. It is not
        the material acceptance NA of an index step.
        """
        diameter = self.mode_field_diameter
        if np.any(diameter <= 0):
            raise ValueError("Unresolved mode diameter")
        return 2 * self.wavelength / (np.pi * diameter)

    def _region(self, *, region) -> np.ndarray:
        """Select triangles by geometry name or Boolean mask of shape (T,)."""
        if isinstance(region, str):
            if region not in self.region_names:
                raise ValueError(f"Unknown region {region!r}. Available regions: {self.region_names}")
            return self.cell_labels == self.region_names.index(region)
        mask = np.asarray(region)
        if mask.dtype.kind != "b" or mask.shape != (len(self.space.cells),):
            raise ValueError("Expected a region name or one Boolean per cell")
        return mask

    def confinement_factor(self, *, region: str | ArrayLike) -> np.ndarray:
        """Return the electric intensity fraction per mode in a named region or cell mask.

        Integrates all three electric components outside the PML, without
        refractive-index weighting or material gain factors.
        """
        weights, electric, _ = self._integration_fields()
        intensity = (weights[:, None] * np.sum(abs(electric) ** 2, axis=1)).reshape(-1, len(self.space.cells), len(self.effective_indices)).sum(axis=0)
        total = intensity.sum(axis=0)
        if np.any(total <= 0):
            raise ValueError("Confinement requires nonzero physical intensity")
        return intensity[self._region(region=region)].sum(axis=0) / total

    def _cell_power_fractions(self) -> np.ndarray:
        """Return dimensionless axial flux contributions with shape (T, M)."""
        weights, electric, magnetic = self._integration_fields()
        flux = 0.5 * weights[:, None] * (electric[:, 0] * magnetic[:, 1].conj() - electric[:, 1] * magnetic[:, 0].conj()).real
        cells = flux.reshape(-1, len(self.space.cells), len(self.effective_indices)).sum(axis=0)
        total = cells.sum(axis=0)
        if np.any(abs(total) <= np.finfo(float).eps * abs(cells).sum(axis=0)):
            raise ValueError("Power fractions require nonzero net axial power")
        return cells / total

    def power_fraction(self, *, region: str | ArrayLike) -> np.ndarray:
        """Return signed axial power fractions for a named region or Boolean cell mask."""
        return self._cell_power_fractions()[self._region(region=region)].sum(axis=0)

    @property
    def power_fractions(self) -> dict[str, np.ndarray]:
        """Return signed fractions of physical axial power by region, shape (M,) each.

        Local backward flow can give negative fractions. Materials appearing
        in several regions are reported separately.
        """
        by_region = np.zeros((len(self.region_names), len(self.effective_indices)))
        np.add.at(by_region, self.cell_labels, self._cell_power_fractions())
        return dict(zip(self.region_names, by_region))

    def nonlinear_coefficient(self, *, n2: ArrayLike, region: str | ArrayLike | None = None) -> np.ndarray:
        """Estimate the scalar Kerr coefficient for weak guidance.

        Parameters
        ----------
        n2 : float or array_like of shape (T,)
            Nonlinear refractive index in m²/W, uniform or per triangle.
        region : str or Boolean array of shape (T,), optional
            Restrict the nonlinearity to these cells. Normalization still
            uses the full physical field.

        Returns
        -------
        ndarray, shape (M,)
            Coefficient in 1/(W m). Uses electric intensity and neglects
            vectorial and material-dispersion corrections.
        """
        coefficients = _coefficient(values=n2, count=len(self.space.cells), name="n2")
        if region is not None:
            coefficients = coefficients * self._region(region=region)
        weights, electric, _ = self._integration_fields()
        intensity = np.sum(abs(electric) ** 2, axis=1)
        total = weights @ intensity
        if np.any(total <= 0):
            raise ValueError("Nonlinearity requires nonzero physical intensity")
        weighted = (weights.reshape(-1, len(coefficients)) * coefficients).ravel()
        return (2 * np.pi / self.wavelength) * (weighted @ (intensity**2)) / total**2

    def gaussian_overlap(self, *, waist: float, center=(0.0, 0.0), polarization: ArrayLike | None = None) -> np.ndarray:
        """Estimate coupling to a flat-phase paraxial Gaussian on the physical mesh.

        Parameters
        ----------
        waist : float
            Positive 1/e field radius in meters.
        center : pair of float
            Beam center in mesh coordinates in meters.
        polarization : pair of complex, optional
            Transverse Jones vector. Omit to maximize over constant polarizations.

        Returns
        -------
        ndarray, shape (M,)
            Squared normalized electric overlaps in [0,1]. Both fields are
            normalized on the sampled aperture. Reflection and impedance
            mismatch are excluded.
        """
        radius = _real(values=waist, name="waist")
        origin = _real(values=center, name="center")
        if radius.ndim or radius <= 0 or origin.shape != (2,):
            raise ValueError("Expected a positive waist and a two-coordinate center")
        weights, electric, _ = self._integration_fields()
        gaussian = np.exp(-np.sum(((self._sample_points() - origin) / radius) ** 2, axis=1))
        projection = np.einsum("i,ijm->jm", weights * gaussian, electric[:, :2])
        if polarization is not None:
            jones = _numeric(values=polarization, name="polarization")
            if jones.shape != (2,) or np.linalg.norm(jones) == 0:
                raise ValueError("Expected a nonzero two-component Jones vector")
            projection = (jones.conj() / np.linalg.norm(jones))[None, :] @ projection
        norm = (weights @ gaussian**2) * (weights @ np.sum(abs(electric) ** 2, axis=1))
        if np.any(norm <= 0):
            raise ValueError("Gaussian or mode is unresolved on the physical mesh")
        return np.minimum(1, np.sum(abs(projection) ** 2, axis=0) / norm)

    def pair(self, *, first: int, second: int) -> "VectorModes":
        """Return two distinct zero-based modes in the requested order for pair analysis."""
        if first == second or any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.effective_indices) for i in (first, second)):
            raise ValueError("Expected two distinct valid mode indices")
        return self._transform(order=np.array([first, second]), scale=np.ones(2))

    @property
    def birefringence(self) -> float:
        """Return absolute real index splitting of exactly two modes, dimensionless.

        Select orthogonal polarization partners to interpret this as birefringence.
        """
        if len(self.effective_indices) != 2:
            raise ValueError("Select exactly two modes using pair(first=..., second=...)")
        return float(abs(self.effective_indices[0].real - self.effective_indices[1].real))

    @property
    def beat_length(self) -> float:
        """Return the 2π phase beat length in meters, infinite for equal real indices."""
        splitting = self.birefringence
        return float(self.wavelength / splitting) if splitting else np.inf

    @property
    def coupling_length(self) -> float:
        """Return half the beat length in meters for a symmetric two-guide coupler.

        Full transfer assumes matched, lossless guides and even/odd supermodes.
        """
        return self.beat_length / 2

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
        tensor (3, 3) or (T, 3, 3) in Cartesian order. For T=3 supply
        full tensors per triangle to distinguish legacy diagonal arrays.
    rotation : Rotation, optional
        Cyclic phase class on a fitted sector with matching radial sides.
    symmetry_x, symmetry_y : str, optional
        "electric" or "magnetic" mirror on the corresponding minimum face
        of an already reduced mesh. Omit the PML on that face.
    count : int
        Number of modes nearest the shift in squared index for diagonal
        input or signed index for full tensor input.
    order : int
        First-family Nédélec degree 1 or 2 with matching nodal degree.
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
        Matched Nédélec and nodal degree, one or two.
    rotation : Rotation, optional
        Cyclic phase class on a fitted sector with matching radial sides.
    symmetry_x, symmetry_y : str, optional
        Electric or magnetic mirror at the minimum x or y boundary.
    """

    space: FunctionSpace
    order: int = 1
    symmetry_x: str | None = None
    symmetry_y: str | None = None
    rotation: Rotation | None = None

    def __post_init__(self):
        """Validate element degree before constructing the native plan."""
        if isinstance(self.order, bool) or not isinstance(self.order, (int, np.integer)) or self.order not in (1, 2):
            raise ValueError("Expected order 1 or 2")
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
        thickness = _real(values=pml_thickness, name="pml_thickness")
        if thickness.shape not in ((), (2,)) or np.any(thickness < 0):
            raise ValueError("Expected nonnegative scalar or two PML widths")
        wavelength, pml_strength, rtol = _real(values=[wavelength, pml_strength, rtol], name="controls")
        if not (wavelength > 0 and pml_strength > 0 and 0 < rtol < 1):
            raise ValueError("Invalid wavelength, PML or iteration controls")
        target = complex(_numeric(values=target_index, name="target_index").item())
        k0 = 2 * np.pi / wavelength
        cells = space.cells
        nt = len(cells)
        tensor = False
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
        angle = _real(values=bend_angle, name="bend_angle")
        if angle.ndim:
            raise ValueError("Expected a scalar bend angle in radians")
        metric = 1.0
        if bend_radius is not None:
            radius = _real(values=bend_radius, name="bend_radius")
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
        factors = (left - right * shift).factorize()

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
                raise RuntimeError(f"Arnoldi residual exceeds tolerance: {residual.max():.3g}")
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
                    raise RuntimeError("Singular projected eigenproblem")
                eigenvalues = shift + 1 / values[selected]
                field = q @ vectors[:, selected]
                residual = backward_error(field=field, eigenvalues=eigenvalues)
                residual_history.append(float(residual.max()))
                if iteration_callback is not None:
                    iteration_callback(iteration=iterations, residual=residual_history[-1])
                if np.all(residual <= rtol):
                    break
            else:
                raise RuntimeError(f"Vector mode iteration did not converge, largest residual {residual.max():.3g}")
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
    grid = _real(values=wavelengths, name="wavelengths")
    if grid.ndim != 1 or grid.size == 0 or grid.min() <= 0 or np.any(np.diff(grid) <= 0):
        raise ValueError("Expected increasing positive wavelengths")
    if (refractive_index is None) == (permittivity is None):
        raise ValueError("Specify exactly one material representation")
    key = "permittivity" if refractive_index is None else "refractive_index"
    materials = _numeric(values=permittivity if refractive_index is None else refractive_index, name=key)
    if refractive_index is not None and materials.shape not in ((), (len(space.cells),), (len(grid), len(space.cells))):
        raise ValueError("Invalid material table shape")
    varying = materials.ndim == (4 if refractive_index is None else 2)
    if varying and len(materials) != len(grid):
        raise ValueError("Expected one material table per wavelength")
    solver = MaxwellSolver(space=space, order=options.pop("order", 1), symmetry_x=options.pop("symmetry_x", None), symmetry_y=options.pop("symmetry_y", None), rotation=options.pop("rotation", None))
    cases = [dict(wavelength=wave, target_index=target_index, count=count, **{key: materials[i] if varying else materials}, **options) for i, wave in enumerate(grid)]
    results = solver._sequence(cases=cases, workers=workers, warm_start=warm_start)
    return track_modes(results=results, degeneracy_tolerance=degeneracy_tolerance, minimum_overlap=minimum_overlap)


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


def _spectral_derivative(*, wavelengths: ArrayLike, effective_indices: ArrayLike, slope: bool) -> np.ndarray:
    """Differentiate the local real-index polynomial in scaled wavelength coordinates."""
    grid = _real(values=wavelengths, name="wavelengths")
    indices = _numeric(values=effective_indices, name="effective_indices").real
    minimum = 4 if slope else 3
    if grid.ndim != 1 or len(grid) < minimum or grid[0] <= 0 or np.any(np.diff(grid) <= 0) or indices.ndim not in (1, 2) or len(indices) != len(grid) or not indices.size:
        raise ValueError(f"Expected at least {minimum} increasing positive wavelengths and matching indices")
    count = min(5, len(grid))
    result = np.empty_like(indices)
    for i, wave in enumerate(grid):
        start = min(max(i - count // 2, 0), len(grid) - count)
        selection = slice(start, start + count)
        offsets = grid[selection] - wave
        scale = np.max(np.abs(offsets))
        # Centering the values removes the large constant phase index before
        # differentiating small changes on a potentially nonuniform grid.
        matrix = np.vander(offsets / scale, N=count, increasing=True)
        coefficients = np.linalg.solve(matrix, indices[selection] - indices[i])
        second = 2 * coefficients[2] / scale**2
        result[i] = -(second + wave * 6 * coefficients[3] / scale**3 if slope else wave * second) / 299792458
    return result


def chromatic_dispersion(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> np.ndarray:
    """Calculate D = −λ nʺ/c for tracked optical branches.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least three increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W,M)
        Tracked indices, with one column per branch. Uses the real part.

    Returns
    -------
    ndarray
        D in s/m² with the input index shape. Multiply by 1e6 for ps/(nm km).
        Uses up to five neighboring samples with one-sided endpoint stencils.
    """
    return _spectral_derivative(wavelengths=wavelengths, effective_indices=effective_indices, slope=False)


def dispersion_slope(*, wavelengths: ArrayLike, effective_indices: ArrayLike) -> np.ndarray:
    """Calculate the wavelength derivative of chromatic dispersion.

    Parameters
    ----------
    wavelengths : array_like, shape (W,)
        At least four increasing vacuum wavelengths in meters.
    effective_indices : array_like, shape (W,) or (W,M)
        Tracked complex or real indices. Only the real part is differentiated.

    Returns
    -------
    ndarray
        Slope in s/m³ with the input index shape. Multiply by 1e-3 for
        ps/(nm² km). Check grid convergence because the third derivative
        amplifies numerical noise and mode tracking errors.
    """
    return _spectral_derivative(wavelengths=wavelengths, effective_indices=effective_indices, slope=True)
