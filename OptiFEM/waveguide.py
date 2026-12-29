"""Centered waveguide cross sections, parameter scans and resolution studies."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter
from collections.abc import Callable, Iterable, Mapping
import numpy as np
from numpy.typing import ArrayLike
from .multiphysics import MultiphysicsMaterial, StaticField
from .materials import AnisotropicMaterial, Material, material_library
from .design import sensitivity, optimize_pml, PMLResult, SensitivityResult
from .symmetry import Rotation
from .tracking import track_modes
from .verification import VerificationResult, verify_modes
from .maxwell import MaxwellSolver, VectorModes, solve_vector_modes, sweep_vector_modes
from . import _native
from .space import FunctionSpace
from .meshes import curve_inclusions, inclusion_mesh
from .core.arrays import _magnitude, _coefficient, _real, _workers


def _material(*, value) -> Material | AnisotropicMaterial | MultiphysicsMaterial:
    """Resolve a library name, scalar, external material or index function."""
    if isinstance(value, str):
        return material_library[value]
    return value if isinstance(value, (Material, AnisotropicMaterial, MultiphysicsMaterial)) else Material(index=value)


@dataclass(frozen=True)
class WaveguideMesh:
    """Triangular space with per-cell integer labels indexing names and models."""

    space: FunctionSpace
    labels: np.ndarray
    names: tuple[str, ...]
    models: tuple[Material | AnisotropicMaterial | MultiphysicsMaterial, ...]

    def _annotate(self, *, modes: VectorModes) -> VectorModes:
        """Preserve the region partition when returning solver results."""
        return replace(modes, region_names=self.names, cell_labels=self.labels)

    def refractive_index(self, *, wavelength: float, temperature=None) -> np.ndarray:
        """Return cell indices at a vacuum wavelength in m and optional temperature in K."""
        wavelength = _magnitude(wavelength, "m")
        if any(isinstance(getattr(model, "optical", model), AnisotropicMaterial) for model in self.models):
            raise ValueError("Tensor materials have no scalar index")
        base = np.array([model(wavelength=wavelength) for model in self.models])[self.labels]
        if temperature is not None:
            base = base + self._index_shift(temperature=temperature)
        return base

    def _index_shift(self, *, temperature):
        """Apply each region's index derivative relative to its reference temperature."""
        temperature = _magnitude(temperature, "K")
        if isinstance(temperature, StaticField):
            temperature.check_mesh(space=self.space)
            if temperature.kind != "thermal":
                raise ValueError("Expected a thermal field")
            temperature = temperature.cell_values
        data = _coefficient(values=temperature, name="temperature", count=len(self.labels))
        if np.any(data < 0):
            raise ValueError("Temperature must be in kelvin")
        shift = np.zeros(len(self.labels))
        active = False
        for label, model in enumerate(self.models):
            properties = getattr(model, "thermal", None)
            mask = self.labels == label
            if properties is not None and np.any(mask):
                active = True
                shift[mask] = properties.thermo_optic_coefficient * (data[mask] - properties.reference_temperature)
        if not active:
            raise ValueError("No thermal material defined for this section")
        return shift

    def permittivity(self, *, wavelength: float, temperature=None, electric_field=None) -> np.ndarray:
        """Evaluate biased relative optical permittivity in the mesh frame.

        Parameters
        ----------
        wavelength : float
            Vacuum wavelength in m.
        temperature : StaticField or array_like, optional
            Thermal solution, uniform K or (T,) cell temperatures.
        electric_field : StaticField or array_like, optional
            Electrical solution or (2,), (3,), (T,2) or (T,3) field in V/m.
            Two-component data have zero longitudinal field.

        Returns
        -------
        ndarray, shape (T,3,3)
            Apply temperature to indices first, then the Pockels perturbation
            to inverse permittivity. All tensor axes are Cartesian lab axes.
        """
        wavelength = _magnitude(wavelength, "m")
        electric_field = _magnitude(electric_field, "V/m")
        count = len(self.labels)
        shift = self._index_shift(temperature=temperature) if temperature is not None else np.zeros(count)
        if isinstance(electric_field, StaticField):
            electric_field.check_mesh(space=self.space)
            electric_field = electric_field.electric_field
        if electric_field is not None:
            field = _real(values=electric_field, name="electric_field")
            if field.shape not in ((2,), (3,), (count, 2), (count, 3)):
                raise ValueError("Expected an xy or xyz field globally or per cell")
            bias = np.zeros((count, 3))
            bias[:, : field.shape[-1]] = field
        tensors = np.empty((count, 3, 3), complex)
        active = False
        for label, model in enumerate(self.models):
            mask = self.labels == label
            if not np.any(mask):
                continue
            base = model(wavelength=wavelength)
            if np.ndim(base) == 0:
                tensor = (base + shift[mask, None, None]) ** 2 * np.eye(3)
            else:
                tensor = np.broadcast_to(base, (mask.sum(), 3, 3))
                if np.any(shift[mask]):
                    if np.iscomplexobj(base) and np.any(base.imag) or not np.allclose(base, base.T, atol=1e-14, rtol=0):
                        raise ValueError("Thermal tensor shifts require real symmetric permittivity")
                    values, axes = np.linalg.eigh(base.real)
                    if np.any(values <= 0):
                        raise ValueError("Thermal tensor shifts require positive principal permittivities")
                    tensor = (axes * (np.sqrt(values) + shift[mask, None])[:, None, :] ** 2) @ axes.T
            response = getattr(getattr(model, "electrical", None), "pockels", None)
            if electric_field is not None and response is not None:
                active = True
                perturbation = np.einsum("ijk,tk->tij", response, bias[mask])
                tensor = np.linalg.inv(np.linalg.inv(tensor) + perturbation)
            tensors[mask] = tensor
        if electric_field is not None and not active:
            raise ValueError("No Pockels tensor defined for this section")
        return tensors

    def _coefficients(self, *, wavelength, temperature=None, electric_field=None):
        """Keep the scalar eigenproblem for isotropic thermal shifts."""
        if electric_field is None and not any(isinstance(getattr(model, "optical", model), AnisotropicMaterial) for model in self.models):
            return dict(refractive_index=self.refractive_index(wavelength=wavelength, temperature=temperature))
        return dict(permittivity=self.permittivity(wavelength=wavelength, temperature=temperature, electric_field=electric_field))

    def solve(self, *, wavelength: float, target_index: complex, temperature=None, electric_field=None, **options) -> VectorModes:
        """Solve optical modes at a wavelength in m on this exact static mesh.

        Accepts the bias inputs of permittivity and solve_vector_modes controls.
        """
        coefficients = self._coefficients(wavelength=wavelength, temperature=temperature, electric_field=electric_field)
        result = solve_vector_modes(space=self.space, wavelength=wavelength, target_index=target_index, **coefficients, **options)
        return self._annotate(modes=result)


@dataclass(frozen=True)
class ConvergenceStudy:
    """Resolution results with one row per order and mesh, in input order.

    Attributes
    ----------
    orders, resolutions, triangles : ndarray, shape (R,)
        Element degree, nominal long-axis subdivisions and actual triangle count.
    seconds : ndarray, shape (R,)
        Elapsed wall time per case including meshing.
    effective_indices, effective_area, loss_db_per_m, residuals : ndarray, shape (R,M)
        Shift-ranked indices, areas in m², total attenuation in dB/m and residuals.
    """

    orders: np.ndarray
    resolutions: np.ndarray
    triangles: np.ndarray
    seconds: np.ndarray
    effective_indices: np.ndarray
    effective_area: np.ndarray
    loss_db_per_m: np.ndarray
    residuals: np.ndarray

    @property
    def changes(self) -> np.ndarray:
        """Return absolute index changes by rank, NaN at the first mesh of each degree."""
        changes = np.full(self.effective_indices.shape, np.nan)
        same = np.diff(self.orders) == 0
        changes[1:][same] = abs(np.diff(self.effective_indices, axis=0))[same]
        return changes

    def summary(self) -> str:
        """Return a text table with maximum changes across shift-ranked modes."""
        rows = ["Order  Resolution  Triangles   Seconds   Max |Δn|   Max residual"]
        for degree, level, count, seconds, delta, error in zip(self.orders, self.resolutions, self.triangles, self.seconds, self.changes, self.residuals):
            rows.append(f"{degree:5d} {level:11d} {count:10d} {seconds:9.3g} {delta.max():10.3g} {error.max():14.3g}")
        return "\n".join(rows)

    def plot(self, *, mode: int = 0):
        """Return interactive Plotly index and loss convergence for one zero-based rank."""
        from plotly.subplots import make_subplots

        figure = make_subplots(rows=1, cols=2, subplot_titles=("Real effective index", "Total loss (dB/m)"))
        for degree in np.unique(self.orders):
            mask = self.orders == degree
            for column, values in enumerate((self.effective_indices.real, self.loss_db_per_m), 1):
                figure.add_scatter(x=self.triangles[mask], y=values[mask, mode], name=f"Order {degree}", legendgroup=str(degree), showlegend=column == 1, row=1, col=column)
        figure.update_xaxes(title_text="Triangles")
        return figure


class Waveguide:
    """Build a centered rectangular optical domain with ordered material regions.

    Parameters
    ----------
    size : pair of float
        Width and height in meters, including any absorbing strips.
    background : Material, str, callable or complex
        Scalar or tensor background. Later regions replace earlier ones.
    resolution : int
        Nominal number of intervals along the longest side.
    """

    radial_mesh = False

    def __init__(self, *, size: ArrayLike, background, resolution: int = 24):
        size = _magnitude(size, "m")
        lengths = _real(values=size, name="size")
        if lengths.shape != (2,) or np.any(lengths <= 0):
            raise ValueError("Expected two positive lengths")
        self.size = tuple(lengths)
        self.resolution = resolution
        self.background = _material(value=background)
        self._regions = {}
        self._ellipses = {}

    def _add(self, *, name, material, anchors, level_set):
        """Register a negative-inside shape with mesh anchors in meters."""
        if not isinstance(name, str) or not name or name == "background" or name in self._regions:
            raise ValueError("Expected a unique nonempty region name")
        self._regions[name] = (_material(value=material), anchors, level_set)

    def add_rectangle(self, *, name: str, width: float, height: float, material, position=(0, 0)):
        """Insert an axis-aligned rectangle with dimensions and center in meters."""
        width = _magnitude(width, "m")
        height = _magnitude(height, "m")
        position = _magnitude(position, "m")
        center = _real(values=position, name="position").copy()
        half = _real(values=[width, height], name="dimensions") / 2
        if center.shape != (2,) or half.shape != (2,) or np.any(half <= 0):
            raise ValueError("Invalid rectangle")
        self._add(name=name, material=material, anchors=[center - half, center + half], level_set=lambda points: (abs(points - center) - half).max(axis=1))

    def add_circle(self, *, name: str, radius: float, material, position=(0, 0)):
        """Insert a disk with radius and center in meters."""
        radius = _magnitude(radius, "m")
        position = _magnitude(position, "m")
        self.add_ellipse(name=name, radii=(radius, radius), material=material, position=position)

    def add_ellipse(self, *, name: str, radii: ArrayLike, material, position=(0, 0)):
        """Insert an axis-aligned ellipse with semiaxes and center in meters."""
        radii = _magnitude(radii, "m")
        position = _magnitude(position, "m")
        center = _real(values=position, name="position").copy()
        axes = _real(values=radii, name="radii").copy()
        if center.shape != (2,) or axes.shape != (2,) or np.any(axes <= 0):
            raise ValueError("Expected two positive radii and a center")
        # Sample small inclusions even when the background grid is coarser
        # than their diameter. Further subdivision follows the global spacing.
        self._add(name=name, material=material, anchors=np.linspace(center - axes, center + axes, 7), level_set=lambda points: np.linalg.norm((points - center) / axes, axis=1) - 1)

        self._ellipses[name] = (center, axes)

    def add_polygon(self, *, name: str, vertices: ArrayLike, material):
        """Insert a convex polygon with ordered vertices of shape (N,2) in meters."""
        vertices = _magnitude(vertices, "m")
        corners = _real(values=vertices, name="vertices").copy()
        if corners.ndim != 2 or corners.shape[1] != 2 or len(corners) < 3:
            raise ValueError("Expected at least three planar vertices")
        edges = np.roll(corners, -1, axis=0) - corners
        normals = np.column_stack((edges[:, 1], -edges[:, 0]))
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths == 0):
            raise ValueError("Repeated polygon vertex")
        normals /= lengths[:, None]
        normals *= np.sign(np.sum(corners * normals, axis=1) - normals @ corners.mean(axis=0))[:, None]
        offsets = (corners * normals).sum(axis=1)
        if np.any(np.linalg.norm(normals, axis=1) == 0) or np.any(corners @ normals.T - offsets > 1e-12 * lengths.max()):
            raise ValueError("Expected a nondegenerate convex polygon in perimeter order")
        self._add(name=name, material=material, anchors=[*corners, corners.mean(axis=0)], level_set=lambda points: (points @ normals.T - offsets).max(axis=1))

    def mesh(
        self,
        *,
        resolution: int | None = None,
        symmetry_x=None,
        symmetry_y=None,
        region_operations=None,
        feature_resolution: int = 1,
        region_refinement: Mapping[str, int] | None = None,
        refinement_seeds: tuple[ArrayLike, ArrayLike] | None = None,
        max_triangles: int | None = None,
        fit_interfaces: bool = False,
        quality_passes: int = 0,
        unstructured: bool = False,
        curved: bool = False,
        mesh_wavelength: float | None = None,
    ) -> WaveguideMesh:
        """Mesh the domain and split cut triangles along interpolated interfaces.

        Parameters
        ----------
        resolution : int, optional
            Override the nominal long-axis subdivision count.
        symmetry_x, symmetry_y : str, optional
            Retain the positive portion for an electric or magnetic mirror.
            The caller must ensure the material distribution has that symmetry.
        feature_resolution : int, optional
            Minimum subdivisions between distinct projected geometry anchors
            along each axis (1–8). Resolves thin gaps and curved shape spans.
            This tensor grid also refines strips outside each feature.
        region_refinement : mapping of str to int, optional
            Multiply subdivisions by 1–4 within the projected anchor spans
            of named shapes. Overlapping spans take the largest factor.
            This refines full grid strips along each coordinate axis.
        refinement_seeds : pair of one-dimensional arrays, optional
            X and Y coordinates in meters, relative to the domain center.
            Bisect each containing grid interval once before interface fitting.
            Repeated seeds in the same interval cause only one split.
        max_triangles : int, optional
            Reject larger grids before allocating points and cells.
        fit_interfaces : bool
            Locate shared edge crossings by batched bisection of the true
            level set. Retain straight segments between crossings.
        mesh_wavelength : float, optional
            Vacuum wavelength in metres for the unstructured optical path.
            Cap target lengths at one eighth of each local wavelength and
            one third of an amplitude attenuation length.
        curved : bool, optional
            Use a constrained mesh with shared quadratic ellipse edges.
            Requires separated ellipses and a full rectangular domain.
        unstructured : bool, optional
            Use a graded constrained triangulation for separated ellipses.
            Other geometry, mirror cuts and Booleans retain the fitted grid.
        quality_passes : int, optional
            Up to eight local smoothing and diagonal exchange passes.
            Keep boundary and final material interface edges intact. No
            triangles are added. Zero preserves the original connectivity.
        region_operations : sequence of str, optional
            One operation per shape in insertion order. Each "layer" starts
            a new region. Subsequent "union", "subtract" and "intersect"
            operations modify its area and retain its material. Later layers
            take priority. At most 62 shapes can use this representation.

        Returns
        -------
        WaveguideMesh
            Linear triangles with straight interface segments. Refine to resolve
            curvature and narrow gaps. Material overlaps follow insertion order.
        """
        mesh_wavelength = _magnitude(mesh_wavelength, "m")
        level = self.resolution if resolution is None else resolution
        if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or level < 2:
            raise ValueError("Expected at least two subdivisions")
        if region_operations is not None:
            region_operations = tuple(region_operations)
            if len(region_operations) != len(self._regions) or len(region_operations) > 62 or (region_operations and region_operations[0] != "layer") or any(op not in ("layer", "union", "subtract", "intersect") for op in region_operations):
                raise ValueError("Supply one operation per shape, starting with a layer (up to 62 shapes).")
        mirrors = (symmetry_x, symmetry_y)
        if any(mirror not in (None, "electric", "magnetic") for mirror in mirrors):
            raise ValueError("Choose electric or magnetic symmetry")
        if type(feature_resolution) is not int or not 1 <= feature_resolution <= 8:
            raise ValueError("Choose 1–8 subdivisions per feature")
        refinement = {} if region_refinement is None else region_refinement
        if not isinstance(refinement, Mapping) or any(name not in self._regions or type(factor) is not int or not 1 <= factor <= 4 for name, factor in refinement.items()):
            raise ValueError("Use existing shape names and integer refinement factors from 1 to 4")
        if refinement_seeds is not None and (not isinstance(refinement_seeds, (tuple, list)) or len(refinement_seeds) != 2):
            raise ValueError("Provide x and y refinement seeds.")
        if type(quality_passes) is not int or not 0 <= quality_passes <= 8:
            raise ValueError("Choose zero to eight mesh quality passes.")
        if type(curved) is not bool or type(unstructured) is not bool:
            raise ValueError("Choose unstructured sizing on or off.")
        unstructured = unstructured or curved
        if mesh_wavelength is not None and (not unstructured or not 0 < mesh_wavelength < np.inf):
            raise ValueError("Provide a positive wavelength for unstructured meshing.")
        if unstructured and self._ellipses and len(self._ellipses) == len(self._regions) and not any(mirrors) and all(op == "layer" for op in region_operations or ()):
            centers, radii = zip(*self._ellipses.values())
            spacing = max(self.size) / level
            targets = [min(spacing, axis.min() / feature_resolution) / refinement.get(name, 1) for name, (_, axis) in self._ellipses.items()]
            if mesh_wavelength is not None:
                limits = []
                for material in [self.background, *(entry[0] for entry in self._regions.values())]:
                    value = material(wavelength=mesh_wavelength)
                    indices = np.sqrt(np.linalg.eigvals(value).astype(complex)) if np.ndim(value) else np.array([value])
                    limits.append(mesh_wavelength / max(8 * abs(indices.real).max(), 6 * np.pi * abs(indices.imag).max(), 1e-12))
                spacing = min(spacing, limits[0])
                targets = np.minimum(targets, limits[1:])
            space = inclusion_mesh(size=self.size, centers=centers, radii=radii, spacing=spacing, targets=targets, seeds=refinement_seeds, max_triangles=2000000 if max_triangles is None else max_triangles)
            if space is not None:
                if quality_passes:
                    space = space.optimized(passes=quality_passes)
                if curved:
                    space = curve_inclusions(space=space, centers=centers, radii=radii)
                return WaveguideMesh(space=space, labels=space.cell_labels, names=("background", *self._regions), models=(self.background, *(entry[0] for entry in self._regions.values())))
        if curved:
            raise ValueError("Curved inclusion meshing requires separated ellipses without mirror cuts or Booleans.")
        axes = []
        for axis, length in enumerate(self.size):
            spans = [(min(pt[axis] for pt in positions), max(pt[axis] for pt in positions), refinement[name]) for name, (_, positions, _) in self._regions.items() if name in refinement]
            anchors = [p[axis] for _, positions, _ in self._regions.values() for p in positions if abs(p[axis]) < length / 2]
            if mirrors[axis] is not None:
                anchors.append(0.0)
            boundaries = np.unique([-length / 2, *anchors, length / 2])
            boundaries = boundaries[np.r_[True, np.diff(boundaries) > length * 1e-12]]
            boundaries[-1] = length / 2
            segments = []
            for start, end in zip(boundaries, boundaries[1:]):
                count = max(feature_resolution, int(np.ceil((end - start) * level / max(self.size) - 1e-12)))
                if spans:
                    midpoint = (start + end) / 2
                    count *= max((factor for low, high, factor in spans if low <= midpoint <= high), default=1)
                segments.extend(np.linspace(start, end, count, endpoint=False))
            segments.append(length / 2)
            if refinement_seeds is not None:
                seeds = np.asarray(refinement_seeds[axis])
                if seeds.ndim != 1 or seeds.dtype.kind not in "iuf" or not np.all(np.abs(seeds) <= length / 2):
                    raise ValueError("Refinement seeds must lie inside the domain.")
                grid = np.asarray(segments)
                indices = np.unique(np.searchsorted(grid, seeds, side="right").clip(1, len(grid) - 1))
                segments = np.sort(np.concatenate((grid, (grid[indices - 1] + grid[indices]) / 2)))
            axes.append(segments)
        if max_triangles is not None:
            if type(max_triangles) is not int or max_triangles < 1:
                raise ValueError("Choose a positive integer triangle limit")
            if 2 * (len(axes[0]) - 1) * (len(axes[1]) - 1) > max_triangles:
                raise ValueError(f"Reduce resolution or refinement to stay within {max_triangles:,} triangles.")
        x, y = np.meshgrid(*axes)
        points = np.column_stack((x.ravel(), y.ravel()))
        stride = len(axes[0])
        first = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
        cells = np.vstack([first[:, None] + offset for offset in ([0, 1, stride + 1], [0, stride + 1, stride])])
        labels = np.zeros(len(cells), dtype=np.int64)
        for label, (name, (_, _, level_set)) in enumerate(self._regions.items(), 1):
            values = level_set(points)
            magnitude = np.abs(values)
            values[magnitude < 1e-12 * magnitude.max()] = 0
            samples = values[cells]
            # Three fixed corners. Avoid repeated reductions over short rows.
            first_value, second_value, third_value = samples.T
            inside = (first_value <= 0) & (second_value <= 0) & (third_value <= 0)
            cut = ~inside & ((first_value < 0) | (second_value < 0) | (third_value < 0))
            # For constructive geometry, inherit every membership bit on each
            # split piece. Centroid retesting would move curved interfaces.
            if region_operations is None:
                labels[inside] = label
            else:
                bit = 1 << (label - 1)
                labels[inside] |= bit
            # A shared edge must have exactly one intersection for both neighboring cells.
            intersections = {}
            extra = []
            pieces = []
            owners = []
            for triangle, previous in zip(cells[cut], labels[cut]):
                interior = label if region_operations is None else previous | bit
                for side, owner in ((1, interior), (-1, previous)):
                    polygon = []
                    for a, b in zip(triangle, np.roll(triangle, -1)):
                        if side * values[a] <= 0:
                            polygon.append(a)
                        if values[a] * values[b] < 0:
                            edge = tuple(sorted((a, b)))
                            if edge not in intersections:
                                intersections[edge] = len(points) + len(extra)
                                extra.append(points[a] + (points[b] - points[a]) * values[a] / (values[a] - values[b]))
                            polygon.append(intersections[edge])
                    for j in range(1, len(polygon) - 1):
                        pieces.append((polygon[0], polygon[j], polygon[j + 1]))
                        owners.append(owner)
            if extra:
                if fit_interfaces:
                    # Solve once per shared edge. The two sides of an interface
                    # must reuse exactly the same vertex even at unequal scales.
                    a, b = np.asarray(list(intersections)).T
                    left, right = points[a], points[b]
                    negative = values[a] < 0
                    for _ in range(44):
                        middle = (left + right) / 2
                        advance = (level_set(middle) < 0) == negative
                        left[advance] = middle[advance]
                        right[~advance] = middle[~advance]
                    extra = (left + right) / 2
                if max_triangles is not None and len(cells) - int(cut.sum()) + len(pieces) > max_triangles:
                    raise ValueError(f"Fitted interfaces exceed the limit of {max_triangles:,} triangles.")
                points = np.vstack((points, extra))
                cells = np.vstack((cells[~cut], pieces))
                labels = np.concatenate((labels[~cut], owners))
            if not np.any(labels == label if region_operations is None else labels & bit):
                raise ValueError(f"Region {name} has no resolved area in the domain")
        if region_operations:
            membership = labels
            labels = np.zeros_like(membership)
            owner = 1
            mask = (membership & 1) != 0
            for index, operation in enumerate(region_operations[1:], start=1):
                region = (membership & (1 << index)) != 0
                if operation == "layer":
                    labels[mask] = owner
                    owner = index + 1
                    mask = region
                elif operation == "union":
                    mask |= region
                elif operation == "subtract":
                    mask &= ~region
                else:
                    mask &= region
            labels[mask] = owner
        for axis, mirror in enumerate(mirrors):
            if mirror is not None:
                keep = points[cells, axis].mean(axis=1) >= 0
                labels = labels[keep]
                vertices, inverse = np.unique(cells[keep], return_inverse=True)
                cells = inverse.reshape(-1, 3)
                points = points[vertices]
        names = ("background", *self._regions)
        if quality_passes:
            # The optimizer uses the final Boolean ownership to lock interfaces.
            space = FunctionSpace._from_native(space=_native.Space(points, cells, labels, names))
            if space.cell_quality.min() < 0.65:
                space = space.optimized(passes=quality_passes)
        else:
            space = FunctionSpace(points=points, cells=cells)
        return WaveguideMesh(space=space, labels=labels, names=names, models=(self.background, *(entry[0] for entry in self._regions.values())))

    def _section(self, *, options, resolution=None):
        """Cut a rectangular section at each requested center plane."""
        mirrors = {key: options[key] for key in ("symmetry_x", "symmetry_y") if options.get(key) is not None}
        rotation = options.get("rotation")
        if rotation is not None:
            if mirrors or not self.radial_mesh or not isinstance(rotation, Rotation):
                raise ValueError("Rotation requires a fitted circular guide without mirrors")
            mirrors["rotation"] = rotation
        for key in ("curved", "unstructured", "region_refinement", "feature_resolution", "max_triangles"):
            if key in options:
                mirrors[key] = options.pop(key)
        return self.mesh(resolution=resolution, **mirrors)

    def sensitivity(self, *, steps: dict[str, float], **options) -> dict[str, SensitivityResult]:
        """Differentiate real solve inputs such as wavelength and bend radius in m.

        Supply nominal values as solve keywords and absolute perturbations
        in steps. Use fem.sensitivity with a geometry factory for dimensions.
        """
        if not steps.keys() <= {"wavelength", "bend_radius", "bend_angle", "pml_strength"} or not steps.keys() <= options.keys():
            raise ValueError("Provide nominal continuous solve parameters for all steps")
        units = {"wavelength": "m", "bend_radius": "m", "bend_angle": "rad", "pml_strength": "dimensionless"}
        steps = {key: _magnitude(value, units[key]) for key, value in steps.items()}
        for key in steps:
            options[key] = _magnitude(options[key], units[key])
        return sensitivity(solve=lambda **values: self.solve(**(options | values)), parameters={key: options[key] for key in steps}, steps=steps)

    def optimize_pml(self, *, wavelength: float, target_index: complex, **options) -> PMLResult:
        """Search exterior absorbing layers using the controls of optimize_pml."""
        return optimize_pml(guide=self, wavelength=wavelength, target_index=target_index, **options)

    def solve(self, *, wavelength: float, target_index: complex, resolution: int | None = None, pml=None, **options) -> VectorModes:
        """Return vector modes near target_index at a vacuum wavelength in m.

        With pml="auto", add strips outside the box and require a passing
        optimize_pml result. Manual pml_thickness occupies the inside of the box.
        Mirrors restrict all fields and integrals to the retained portion.
        """
        wavelength = _magnitude(wavelength, "m")
        if pml is not None:
            if pml != "auto" or resolution is not None:
                raise ValueError("Use pml='auto' with resolutions for automatic optimization")
            search = self.optimize_pml(wavelength=wavelength, target_index=target_index, **options)
            if not search.verification.converged:
                raise RuntimeError("PML stability unresolved. Inspect optimize_pml() diagnostics")
            return search.verification.modes
        section = self._section(options=options, resolution=resolution)
        return section.solve(wavelength=wavelength, target_index=target_index, **options)

    def sweep(self, *, wavelengths: ArrayLike, target_index: complex, workers: int = 1, **options) -> list[VectorModes]:
        """Track branches on one mesh over increasing vacuum wavelengths (m)."""
        wavelengths = _magnitude(wavelengths, "m")
        grid = _real(values=wavelengths, name="wavelengths")
        if grid.ndim != 1 or not grid.size:
            raise ValueError("Expected a wavelength vector")
        section = self._section(options=options)
        bias = {key: options.pop(key) for key in ("temperature", "electric_field") if key in options}
        rows = [section._coefficients(wavelength=wave, **bias) for wave in grid]
        key = next(iter(rows[0]))
        table = np.stack([row[key] for row in rows])
        result = sweep_vector_modes(space=section.space, wavelengths=grid, **{key: table}, target_index=target_index, workers=workers, **options)
        return [section._annotate(modes=mode) for mode in result]

    def sweep_bending_radius(self, *, radii: ArrayLike, wavelength: float, target_index: complex, bend_angle: float = 0, workers: int = 1, minimum_overlap: float = 0, warm_start: bool = False, **options) -> list[VectorModes]:
        """Track vector modes across positive radii in meters in the supplied order.

        The angle in radians points toward increasing radius. All cases share
        a mesh, the native Maxwell plan and the same vacuum wavelength in meters.
        """
        radii = _magnitude(radii, "m")
        wavelength = _magnitude(wavelength, "m")
        bend_angle = _magnitude(bend_angle, "rad")
        grid = _real(values=radii, name="radii")
        if grid.ndim != 1 or not grid.size or np.any(grid <= 0):
            raise ValueError("Expected a nonempty vector of positive radii")
        section = self._section(options=options)
        solver = MaxwellSolver(space=section.space, order=options.pop("order", 1), symmetry_x=options.pop("symmetry_x", None), symmetry_y=options.pop("symmetry_y", None), rotation=options.pop("rotation", None))
        bias = {key: options.pop(key) for key in ("temperature", "electric_field") if key in options}
        coefficients = section._coefficients(wavelength=wavelength, **bias)
        cases = [dict(wavelength=wavelength, target_index=target_index, **coefficients, bend_radius=radius, bend_angle=bend_angle, **options) for radius in grid]
        result = track_modes(results=solver._sequence(cases=cases, workers=workers, warm_start=warm_start), minimum_overlap=minimum_overlap)
        return [section._annotate(modes=mode) for mode in result]

    def verify(self, *, wavelength: float, target_index: complex, **options) -> VerificationResult:
        """Check mesh and boundary sensitivity using the options of verify_modes."""
        return verify_modes(guide=self, wavelength=wavelength, target_index=target_index, **options)

    def convergence_study(self, *, resolutions: Iterable[int], orders: Iterable[int] = (1, 2), workers: int = 1, **options) -> ConvergenceStudy:
        """Compare increasing mesh resolutions for each order using solve options.

        Results follow squared-index distance to the shift. Verify mode identity
        near crossings before interpreting differences as convergence.
        """
        levels = tuple(resolutions)
        degrees = tuple(orders)
        if len(levels) < 2 or np.any(np.diff(levels) <= 0) or not degrees or len(set(degrees)) != len(degrees):
            raise ValueError("Provide increasing resolutions and distinct orders")

        def measure(case):
            """Time a complete solve and retain only per-mode diagnostics."""
            degree, level = case
            start = perf_counter()
            modes = self.solve(order=degree, resolution=level, **options)
            return degree, level, len(modes.space.cells), perf_counter() - start, modes.effective_indices, modes.effective_area, modes.loss_db_per_m, modes.residuals

        with ThreadPoolExecutor(max_workers=_workers(workers=workers)) as pool:
            rows = list(pool.map(measure, [(degree, level) for degree in degrees for level in levels]))
        return ConvergenceStudy(*(np.asarray(column) for column in zip(*rows)))


def parameter_sweep(*, solve: Callable[..., VectorModes], cases: Iterable[dict], workers: int = 1, track: bool = False, minimum_overlap: float = 0) -> list[VectorModes]:
    """Evaluate independent parameter dictionaries in order with optional mode tracking.

    Parameters
    ----------
    solve : callable
        Thread-safe keyword solver or geometry factory returning VectorModes.
    cases : iterable of dict
        Keyword arguments for each calculation, using SI magnitudes.
    workers : int
        Number of concurrent solves, each with its own factors.
    track : bool
        Align branches across cases using physical field overlaps.
    minimum_overlap : float
        Reject tracked matches below this confidence.

    Returns
    -------
    list of VectorModes
        Results in input order, including for different meshes.
    """
    with ThreadPoolExecutor(max_workers=_workers(workers=workers)) as pool:
        futures = [pool.submit(solve, **case) for case in cases]
        results = [future.result() for future in futures]
    return track_modes(results=results, minimum_overlap=minimum_overlap) if track else results
