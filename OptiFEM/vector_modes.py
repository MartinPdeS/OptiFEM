"""Vector eigenmode fields, overlaps and modal observables."""

from dataclasses import dataclass, replace
import numpy as np
from numpy.typing import ArrayLike
from .space import FunctionSpace
from .core.arrays import _coefficient, _numeric, _real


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

    def resolved_modes(self, *, minimum_physical_fraction=0.01, residual_tolerance=1e-8) -> np.ndarray:
        """Screen suspect eigenpairs in solver order.

        Parameters
        ----------
        minimum_physical_fraction : float
            Minimum fraction of area-weighted centroid electric intensity
            outside the absorbing layer, between zero and one.
        residual_tolerance : float
            Maximum relative backward error.

        Returns
        -------
        ndarray of bool, shape (M,)
            Excludes nonfinite, zero and numerically duplicate fields.
            Absorber localization is heuristic. Passing does not establish
            mesh or radiation convergence.
        """
        if not 0 <= minimum_physical_fraction <= 1 or not 0 < residual_tolerance < np.inf:
            raise ValueError("Check physical fraction and residual tolerance.")
        keep = np.isfinite(self.effective_indices) & (self.residuals >= 0) & (self.residuals <= residual_tolerance)
        basis = []
        weight = np.sqrt(self.physical_weights)[:, None]
        for index in np.flatnonzero(keep):
            field = self.electric[:, :, index]
            keep[index] = False
            if not np.isfinite(field).all() or not np.isfinite(self.magnetic[:, :, index]).all():
                continue
            vector = (weight * field).ravel()
            norm = np.linalg.norm(vector)
            total = self.space.measures @ np.sum(abs(field) ** 2, axis=1)
            if not np.isfinite(total) or not norm or norm**2 < minimum_physical_fraction * total * (1 - 1e-12):
                continue
            vector = vector / norm
            for other in basis:
                vector -= np.vdot(other, vector) * other
            independent = np.linalg.norm(vector)
            if independent > 1e-10:
                basis.append(vector / independent)
                keep[index] = True
        return keep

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
