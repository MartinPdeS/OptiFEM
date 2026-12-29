"""Small reference meshes for diffusion and step-index waveguides."""

from collections.abc import Callable
from pathlib import Path
import numpy as np
from .core.tetrahedra import TetrahedralMesh
from .core.planar import fill_planar
from numpy.typing import ArrayLike
from . import _native
from .space import FunctionSpace
from .core.arrays import _magnitude, _real


def box_mesh(*, size: ArrayLike, shape: tuple[int, int, int], order: int = 1, grading: ArrayLike = (1, 1, 1)) -> FunctionSpace:
    """Discretize a rectangular box starting at the origin.

    Parameters
    ----------
    size : array_like, shape (3,)
        Positive side lengths in meters.
    shape : tuple of int
        Number of corner grid nodes along each axis, each at least two.
    order : {1, 2}
        Linear or quadratic spatial basis on straight tetrahedra.
    grading : array_like, shape (3,)
        Per-axis power exponents in [1, 4]. Values above one cluster
        layers at both end faces. Shape counts include both endpoints.

    Returns
    -------
    FunctionSpace
        Six tetrahedra per Cartesian voxel in C node order.
    """
    lengths = _real(values=_magnitude(size, "m"), name="size")
    counts = np.asarray(shape)
    if lengths.shape != (3,) or np.any(lengths <= 0):
        raise ValueError("size requires three positive lengths")
    if counts.shape != (3,) or counts.dtype.kind not in "iu" or np.any(counts < 2):
        raise ValueError("shape requires three integer node counts >= 2")
    if isinstance(order, bool) or order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    space = FunctionSpace._from_native(space=_native.Space.box(lengths, counts))
    exponents = _real(values=grading, name="grading")
    if exponents.shape != (3,) or np.any((exponents < 1) | (exponents > 4)):
        raise ValueError("grading requires three powers in [1, 4]")
    if np.any(exponents != 1):
        coordinates = space.points / lengths
        distance = np.minimum(coordinates, 1 - coordinates).clip(0, 0.5)
        graded = 0.5 * (2 * distance) ** exponents
        space = FunctionSpace(points=lengths * np.where(coordinates <= 0.5, graded, 1 - graded), cells=space.cells)
    return space if order == 1 else space.quadratic()


def fiber_mesh(*, core_radius: float, outer_radius: float, resolution: int = 12, order: int = 1) -> FunctionSpace:
    """Triangulate a circular fiber with an interface at the core radius.

    Parameters
    ----------
    core_radius, outer_radius : float
        Core and computational boundary radii in meters.
    resolution : int
        Radial intervals in the core. Cladding spacing grows with radius.

    order : {1, 2}
        Linear triangles or quadratic triangles fitted to both circles.

    Returns
    -------
    FunctionSpace
        Use the first three nodes per cell to determine the material.
    """
    if isinstance(order, bool) or order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    radii = _real(values=_magnitude([core_radius, outer_radius], "m"), name="radii")
    if radii.shape != (2,) or not 0 < radii[0] < radii[1]:
        raise ValueError("Require 0 < core_radius < outer_radius")
    if isinstance(resolution, bool) or not isinstance(resolution, (int, np.integer)) or resolution < 2:
        raise ValueError("resolution must be an integer >= 2")
    return FunctionSpace._from_native(space=_native.Space.fiber(*radii, resolution, order))


def _geometry(*, values: ArrayLike, name: str, shape: tuple[int, ...] = (3,)) -> np.ndarray:
    """Validate a scalar length or Cartesian vector in meters."""
    values = _magnitude(values, "dimensionless" if name == "rotation" else "m")
    result = _real(values=values, name=name)
    if result.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return result


class Sample:
    """Build a rectangular sample with named material regions.

    Parameters
    ----------
    size : array_like, shape (3,)
        Positive side lengths in meters.
    origin : array_like, shape (3,)
        Lower corner in meters.

    Notes
    -----
    Regions must fit inside the sample. Later regions take priority
    where materials overlap. Label zero denotes the remaining background.
    """

    def __init__(self, *, size: ArrayLike, origin: ArrayLike = (0, 0, 0)) -> None:
        self._sample = _native.Sample(
            _geometry(values=size, name="size"),
            _geometry(values=origin, name="origin"),
        )

    @classmethod
    def from_packing(cls, *, packing, chord_fraction=None):
        """Convert an explicit nonperiodic PackLab packing into named spheres.

        Parameters
        ----------
        packing : PackLab Monte Carlo result
            Box lengths, positions (N,3) and radii (N,) with physical units.
            Periodic images require a different boundary model.
        chord_fraction : float, optional
            Interface sagitta target relative to each sphere radius.

        Returns
        -------
        Sample
            Coordinates in metres, origin zero. Particle i is particle_i.
        """
        domain = packing.domain
        if domain.use_periodic_boundaries:
            raise ValueError("Periodic packings need periodic images and boundary conditions.")
        size = np.array([v.to("meter").magnitude for v in (domain.length_x, domain.length_y, domain.length_z)])
        centers = _real(values=packing.positions.to("meter").magnitude, name="centers")
        radii = _real(values=packing.radii.to("meter").magnitude, name="radii")
        if radii.ndim != 1 or centers.shape != (len(radii), 3) or np.any(radii <= 0) or np.any(centers < radii[:, None]) or np.any(centers + radii[:, None] > size):
            raise ValueError("Expected complete positive-radius spheres inside the box.")
        if chord_fraction is not None and not 0 < chord_fraction < 1:
            raise ValueError("Use a chord fraction between zero and one.")
        sample = cls(size=size)
        for i, (center, radius) in enumerate(zip(centers, radii)):
            sample.add_sphere(name=f"particle_{i}", center=center, radius=radius, chord_error=None if chord_fraction is None else chord_fraction * radius)
        return sample

    def boundary_layers(self, *, face: str, first: float, count: int, growth: float = 1.4) -> None:
        """Insert planes parallel to a sample wall, preserving tangential spacing.

        Parameters
        ----------
        face : str
            Domain face, e.g. x_min or z_max.
        first : float
            First thickness in metres. Base spacing may subdivide a layer.
        count : int
            Number of layers, between 1 and 256.
        growth : float
            Successive thickness ratio, at least one.
        """
        first = _magnitude(first, "m")
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise ValueError("Layer count must be an integer")
        self._sample.boundary_layers(face, _length(value=first), int(count), growth)

    def feature_sizing(self, *, intervals: int = 2, chord_error: float = 0) -> None:
        """Resolve narrow axis-aligned features and spherical interfaces.

        Parameters
        ----------
        intervals : int
            Minimum subdivisions between distinct box, layer and domain
            planes along their normal. Also target this many intervals
            across narrow gaps between separated spheres, with a graded
            transition around the closest approach. Use 1 to disable.
        chord_error : float
            Target spherical sagitta in metres, zero to disable. This is
            a sizing heuristic before fitting, not a geometric error bound.
        """
        chord_error = _magnitude(chord_error, "m")
        if isinstance(intervals, bool) or not isinstance(intervals, (int, np.integer)):
            raise ValueError("Intervals must be an integer")
        self._sample.feature_sizing(int(intervals), chord_error)

    def add_layer(self, *, name: str, thickness: float, resolution: ArrayLike | None = None) -> None:
        """Stack a full-width layer along positive z, starting at the lower face.

        Parameters
        ----------
        name : str
            Unique material region name.
        thickness : float
            Layer thickness in meters.
        resolution : array_like, optional
            Positive x, y, z spacing limits in meters. Horizontal cuts span
            the box, while depth spacing is confined to this layer.
        """
        thickness = _magnitude(thickness, "m")
        resolution = _magnitude(resolution, "m")
        if resolution is not None:
            spacing = _geometry(values=resolution, name="resolution")
            if np.any(spacing <= 0):
                raise ValueError("Spacing must be positive")
        self._sample.add_layer(name, _geometry(values=thickness, name="thickness", shape=()).item())

        if resolution is not None:
            self._sample.set_spacing(name, spacing)

    def set_spacing(self, *, name: str, resolution: ArrayLike) -> None:
        """Limit lattice spacing over each projection of a layer or box.

        Parameters
        ----------
        name : str
            Existing layer or rectangular inclusion.
        resolution : array_like, shape (3,)
            Positive x, y and z limits in meters. Grid planes extend across
            the domain. Use refine_region for localized isotropic refinement.
        """
        resolution = _magnitude(resolution, "m")
        self._sample.set_spacing(name, _geometry(values=resolution, name="resolution"))

    def add_box(self, *, name: str, origin: ArrayLike, size: ArrayLike) -> None:
        """Add an axis-aligned inclusion.

        Parameters
        ----------
        name : str
            Unique material region name.
        origin, size : array_like, shape (3,)
            Lower corner and side lengths in meters.
        """
        self._sample.add_box(name, _geometry(values=origin, name="origin"), _geometry(values=size, name="size"))

    def add_sphere(self, *, name: str, center: ArrayLike, radius: float, chord_error: float | None = None) -> None:
        """Add a sphere with a triangulated interface.

        Parameters
        ----------
        name : str
            Unique material region name.
        center : array_like, shape (3,)
            Center coordinates in meters.
        radius : float
            Sphere radius in meters.
        chord_error : float, optional
            Target sagitta in meters, strictly between zero and the radius.
            Converts the corresponding circular chord to an interface spacing.
            This is a refinement target, not a bound on surface error.
        """
        radius = _magnitude(radius, "m")
        chord_error = _magnitude(chord_error, "m")
        radius = _geometry(values=radius, name="radius", shape=()).item()
        if chord_error is not None:
            chord_error = _length(value=chord_error)
            if not 0 < chord_error < radius:
                raise ValueError("Chord error must lie between zero and the radius")
            spacing = 2 * np.sqrt(chord_error * (2 * radius - chord_error))
        self._sample.add_sphere(name, _geometry(values=center, name="center"), radius)
        if chord_error is not None:
            self.refine_interface(name=name, resolution=spacing)

    def add_ellipsoid(self, *, name: str, center: ArrayLike, radii: ArrayLike, rotation: ArrayLike | None = None) -> None:
        """Add a rotated ellipsoid.

        Parameters
        ----------
        name : str
            Unique region name.
        center, radii : array_like, shape (3,)
            Center and semi-axes in meters.
        rotation : array_like, shape (3, 3), optional
            Proper orthogonal matrix mapping local axes to world axes.
        """
        self._sample.add_solid(
            name,
            "ellipsoid",
            _geometry(values=center, name="center"),
            _geometry(values=radii, name="radii"),
            _rotation(rotation=rotation),
        )

    def add_cylinder(self, *, name: str, center: ArrayLike, radius: float, height: float, rotation: ArrayLike | None = None) -> None:
        """Add a finite cylinder with flat ends.

        Parameters
        ----------
        name : str
            Unique region name.
        center : array_like, shape (3,)
            Midpoint in meters.
        radius, height : float
            Radius and full height in meters.
        rotation : array_like, shape (3, 3), optional
            Proper rotation of the local z axis into world coordinates.
        """
        radius = _magnitude(radius, "m")
        height = _magnitude(height, "m")
        radius = _length(value=radius)
        self._sample.add_solid(
            name,
            "cylinder",
            _geometry(values=center, name="center"),
            [radius, radius, _length(value=height) / 2],
            _rotation(rotation=rotation),
        )

    def add_rotated_box(self, *, name: str, center: ArrayLike, size: ArrayLike, rotation: ArrayLike) -> None:
        """Add a box rotated about its center.

        Parameters
        ----------
        name : str
            Unique region name.
        center, size : array_like, shape (3,)
            Center and full local side lengths in meters.
        rotation : array_like, shape (3, 3)
            Proper rotation from local to world coordinates.
        """
        self._sample.add_solid(
            name,
            "box",
            _geometry(values=center, name="center"),
            _geometry(values=size, name="size") / 2,
            _rotation(rotation=rotation),
        )

    def add_implicit(self, *, name: str, lower: ArrayLike, upper: ArrayLike, distance: Callable[[np.ndarray], float]) -> None:
        """Fit a zero level set using a scalar signed distance function.

        Parameters
        ----------
        name : str
            Unique region name.
        lower, upper : array_like, shape (3,)
            Enclosing bounds in meters used to choose the initial spacing.
        distance : callable
            Pure function of a world point of shape (3,) in meters. Return
            finite distance in meters, negative inside. Evaluated serially.
            The shape must lie inside the bounds. Refine small features explicitly.
        """
        self._sample.add_implicit(name, _geometry(values=lower, name="lower"), _geometry(values=upper, name="upper"), distance)

    def add_stl(self, *, name: str, path: str | Path, scale: float = 1.0, offset: ArrayLike = (0, 0, 0)) -> None:
        """Import an ASCII or binary STL as an implicit inclusion.

        Parameters
        ----------
        name : str
            Unique region name.
        path : str or Path
            Closed, consistently oriented triangle surface without self-intersections.
        scale : float
            Meters per file unit, e.g. 0.001 for millimeters.
        offset : array_like, shape (3,)
            World translation in meters after scaling.

        Notes
        -----
        Each distance evaluation visits every triangle. Use small surfaces
        and check convergence near sharp features.
        """
        data = Path(path).read_bytes()
        scale = _length(value=scale)
        if scale <= 0:
            raise ValueError("STL scale must be positive")
        if len(data) >= 84 and len(data) == 84 + 50 * int.from_bytes(data[80:84], "little"):
            records = np.frombuffer(data, offset=84, dtype=[("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
            vertices = records["vertices"].astype(float).reshape(-1, 3)
        else:
            vertices = np.array(
                [row.split()[1:] for row in data.decode("ascii").splitlines() if row.strip().lower().startswith("vertex ")],
                dtype=float,
            )
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("Invalid STL vertices")
        from .mesh_checks import validate_surface

        world = vertices * scale + _geometry(values=offset, name="offset")
        if len(world) % 3:
            raise ValueError("Incomplete STL triangle.")
        report = validate_surface(triangles=world.reshape(-1, 3, 3))
        # Solid-angle membership ignores a global sign. Mixed shell signs
        # can fill an intended cavity, so require explicit review instead.
        if 0 < len(report["reversed_shell_seeds"]) < report["shells"]:
            raise ValueError("Inconsistent shell winding. Review nesting and orient the STL surfaces.")
        self._sample.add_surface(name, world)

    def combine(self, *, name: str, first: str, second: str, operation: str) -> None:
        """Replace two inclusions with a new region before setting refinement.

        Parameters
        ----------
        name : str
            Name of the resulting region, placed last in material order.
        first, second : str
            Names of two existing inclusions.
        operation : {'union', 'intersection', 'difference'}
            Difference subtracts the second solid from the first.
        """
        self._sample.combine(name, first, second, operation)

    def refine_region(self, *, name: str, resolution: float, transition: float = 0) -> None:
        """Set a local target spacing inside a region.

        Parameters
        ----------
        name : str
            Existing region name.
        resolution, transition : float
            Target spacing and width of the linear transition to global
            spacing in meters. Neighboring cells also split for conformity.
        """
        resolution = _magnitude(resolution, "m")
        transition = _magnitude(transition, "m")
        self._sample.refine_region(name, _length(value=resolution), _length(value=transition))

    def refine_interface(self, *, name: str, resolution: float, distance: float = 0, transition: float = 0) -> None:
        """Refine a band on both sides of a region's original surface.

        Parameters
        ----------
        name : str
            Existing region name.
        resolution, distance, transition : float
            Target spacing, band half-width and outer transition in meters.
        """
        resolution = _magnitude(resolution, "m")
        distance = _magnitude(distance, "m")
        transition = _magnitude(transition, "m")
        self._sample.refine_interface(name, _length(value=resolution), _length(value=distance), _length(value=transition))

    def refine_point(self, *, position: ArrayLike, resolution: float, radius: float = 0, transition: float = 0) -> None:
        """Refine around a source, detector or interior point.

        Parameters
        ----------
        position : array_like, shape (3,)
            Center in meters, including points on a sample face.
        resolution, radius, transition : float
            Target spacing, ball radius and outer transition in meters.
        """
        resolution = _magnitude(resolution, "m")
        radius = _magnitude(radius, "m")
        transition = _magnitude(transition, "m")
        self._sample.refine_point(
            _geometry(values=position, name="position"),
            _length(value=resolution),
            _length(value=radius),
            _length(value=transition),
        )

    def mesh(self, *, resolution: ArrayLike, workers: int = 1, optimize: int = 0, order: int = 1, max_cells: int | None = None) -> FunctionSpace:
        """Generate a conforming tetrahedral mesh in C++.

        Parameters
        ----------
        resolution : float or array_like of shape (3,)
            Isotropic or per-axis base spacing in meters. Diagonals can be longer.
        workers : int
            One to 64 workers for native field and surface classification.
        optimize : int
            Number of smoothing and local flip passes after fitting.
        order : {1, 2}
            Add straight edge midpoints after fitting for quadratic fields.
        max_cells : int, optional
            Cap tetrahedra during generation. If required splits exceed the
            limit, raise OverflowError. This does not bound bytes or degrees of freedom.

        Returns
        -------
        FunctionSpace
            Independent labeled mesh. Interfaces are piecewise planar.
            Features smaller than the local spacing may be missed.
        """
        resolution = _magnitude(resolution, "m")
        if isinstance(order, bool) or order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        spacing = _real(values=resolution, name="resolution")
        if spacing.ndim == 0:
            spacing = np.full(3, spacing)
        if spacing.shape != (3,):
            raise ValueError("resolution must be scalar or a vector of length three")
        if max_cells is not None and (isinstance(max_cells, bool) or not isinstance(max_cells, (int, np.integer)) or not 1 <= max_cells <= 2**31 - 1):
            raise ValueError("max_cells must be a positive 32-bit integer.")
        try:
            space = FunctionSpace._from_native(space=self._sample.mesh(spacing, workers, optimize, int(max_cells or 0)))
        except OverflowError as error:
            if max_cells is None:
                raise
            raise OverflowError(f"Mesh generation stopped with max_cells={max_cells}. {error}") from error
        return space if order == 1 else space.quadratic()


def _rotation(*, rotation: ArrayLike | None) -> np.ndarray:
    """Return a local-to-world rotation, defaulting to identity."""
    return np.eye(3) if rotation is None else _geometry(values=rotation, name="rotation", shape=(3, 3))


def _length(*, value: float) -> float:
    """Convert a finite scalar length in meters."""
    value = _magnitude(value, "m")
    return _geometry(values=value, name="length", shape=()).item()


def from_gmsh(*, model, scale: float = 1.0) -> FunctionSpace:
    """Import the active tetrahedral mesh of an optional Gmsh model.

    Parameters
    ----------
    model : gmsh.model
        Live model after mesh generation. Use four-node or ten-node tetrahedra
        of one uniform order. Quadratic edges retain CAD curvature. A volume may belong to at most one physical group.
    scale : float
        Meters per model unit.

    Returns
    -------
    FunctionSpace
        Independent mesh with compact node numbering and volume labels.
        Ungrouped volumes get label zero. Surface groups are omitted.
    """
    return from_tetrahedra(mesh=TetrahedralMesh.from_gmsh(model=model, scale=_length(value=scale)))


def from_tetrahedra(*, mesh, check_topology=False) -> FunctionSpace:
    """Build a finite element space from a Scientific-Mesh SI snapshot.

    Parameters
    ----------
    mesh : TetrahedralMesh
        Linear or quadratic geometry, including compact volume labels.
    check_topology : bool
        Check shared faces, repeated cells and quadratic edge ownership
        before assembly. For quadratic cells also require positive
        Bernstein bounds on the Jacobian throughout each element.
        Requires additional memory for the face table.

    Returns
    -------
    FunctionSpace
        Independent native space. Quadratic midpoints preserve CAD curvature.
    """
    if check_topology:
        report = mesh.topology()
        if not report["valid"]:
            raise ValueError(f"Inconsistent tetrahedral connectivity: {report}")
        if mesh.cells.shape[1] == 10:
            suspect = np.flatnonzero(mesh.jacobian_bounds()[:, 0] <= 0)
            if suspect.size:
                raise ValueError(f"Cannot certify a positive Jacobian for {suspect.size} tetrahedra, starting at cell {suspect[0]}. Check curvature or refine before assembly.")
    points, cells, labels, names = mesh.points, mesh.cells, mesh.labels, list(mesh.names)
    if cells.shape[1] == 4:
        return FunctionSpace._from_native(space=_native.Space(points, cells, labels, names))
    left, right = np.array([[0, 1], [1, 2], [2, 0], [0, 3], [1, 3], [2, 3]]).T
    straight = points.copy()
    straight[cells[:, 4:]] = (points[cells[:, left]] + points[cells[:, right]]) / 2
    base = _native.Space(straight, cells, labels, names)
    # Ignore rounding noise on straight edges to avoid expensive curved
    # quadrature throughout the bulk of a CAD volume.
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(points))
    moved = np.flatnonzero(np.max(abs(straight - points), axis=1) > tolerance).astype(np.int32)
    return FunctionSpace._from_native(space=base.curved(moved, points[moved], 1) if moved.size else base)


def rectangle_mesh(*, size: ArrayLike, shape: tuple[int, int], workers: int = 1) -> FunctionSpace:
    """Split rectangular cells along their ascending diagonal.

    Parameters
    ----------
    size : array_like
        Width and height in meters, starting at the origin.
    shape : tuple of int
        Number of subdivisions along x and y.
    workers : int
        Native threads for geometry.

    Returns
    -------
    FunctionSpace
        First-order triangular mesh.
    """
    lengths = _real(values=_magnitude(size, "m"), name="size")
    counts = np.asarray(shape)
    if lengths.shape != (2,) or np.any(lengths <= 0) or counts.shape != (2,) or counts.dtype.kind not in "iu" or np.any(counts < 1):
        raise ValueError("Expected two positive lengths and two subdivision counts")
    nx, ny = map(int, counts)
    x, y = np.meshgrid(np.linspace(0, lengths[0], nx + 1), np.linspace(0, lengths[1], ny + 1))
    first = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()
    cells = np.vstack([first[:, None] + offset for offset in [[0, 1, nx + 2], [0, nx + 2, nx + 1]]])
    return FunctionSpace(points=np.column_stack((x.ravel(), y.ravel())), cells=cells, workers=workers)


def inclusion_mesh(*, size, centers, radii, spacing, targets, max_triangles=200000, seeds=None, curved=False) -> FunctionSpace | None:
    """Fit separated elliptical inclusions in a centered rectangle.

    Parameters
    ----------
    size : array_like, shape (2,)
        Domain dimensions in metres.
    centers, radii : array_like, shape (N,2)
        Ellipse centers and positive semiaxes in metres.
    spacing : float
        Maximum nominal background spacing in metres.
    targets : array_like, shape (N,)
        Requested inclusion boundary spacing in metres.
    max_triangles : int
        Hard triangle budget.
    curved : bool, optional
        Elevate to six-node triangles and project shared interface nodes onto the ellipses.
    seeds : pair of arrays, optional
        X and Y coordinates in metres where field indicators request
        smaller local spacing.

    Returns
    -------
    FunctionSpace or None
        Labeled linear or curved mesh. Zero is background. Returns None for
        touching or overlapping bounding rectangles and boundary contact
        so the caller can use a Boolean mesher instead.
    """
    size = _magnitude(size, "m")
    centers = _magnitude(centers, "m")
    radii = _magnitude(radii, "m")
    spacing = _magnitude(spacing, "m")
    targets = _magnitude(targets, "m")
    seeds = _magnitude(seeds, "m")
    if type(curved) is not bool:
        raise ValueError("Choose curved geometry on or off.")
    lengths = _real(values=size, name="size")
    origins = _real(values=centers, name="centers")
    axes = _real(values=radii, name="radii")
    steps = _real(values=targets, name="targets")
    if lengths.shape != (2,) or np.any(lengths <= 0) or axes.ndim != 2 or axes.shape[1] != 2 or not len(axes) or origins.shape != axes.shape or steps.shape != (len(axes),) or np.any(axes <= 0) or np.any(steps <= 0) or not 0 < spacing < np.inf or type(max_triangles) is not int or max_triangles < 1:
        raise ValueError("Check domain, ellipse dimensions, spacing and triangle budget.")
    clearance = (lengths / 2 - abs(origins) - axes).min(axis=1)
    for index in range(len(axes)):
        gaps = (abs(origins - origins[index]) - axes - axes[index]).max(axis=1)
        gaps[index] = np.inf
        clearance[index] = min(clearance[index], gaps.min())
    if np.any(clearance <= 0):
        return None
    local = np.minimum(np.minimum(steps, spacing), np.maximum(clearance / 2, steps / 4))
    divisions = np.ceil(lengths / spacing)
    counts = 4 * np.maximum(4, np.ceil(np.pi * axes.max(axis=1) / (2 * local)))
    if 2 * divisions.sum() + 2 * counts.sum() - 2 > max_triangles or np.prod(divisions) > max_triangles:
        raise ValueError("Reduce resolution to fit the budget for triangles.")
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * lengths / 2
    border = np.vstack([np.linspace(corners[i], corners[(i + 1) % 4], int(divisions[i % 2]), endpoint=False) for i in range(4)])
    loops = [border]
    sizes = [np.full(len(border), spacing)]
    for center, axis, step, count in zip(origins, axes, local, counts.astype(int)):
        angle = 2 * np.pi * np.arange(count) / count
        loops.append(center + axis * np.column_stack((np.cos(angle), np.sin(angle))))
        sizes.append(np.full(count, step))
    segments = []
    start = 0
    for loop in loops:
        nodes = start + np.arange(len(loop))
        segments.append(np.column_stack((nodes, np.roll(nodes, -1))))
        start += len(loop)
    points = np.vstack(loops)
    sizes = np.concatenate(sizes)
    if seeds is not None:
        if len(seeds) != 2:
            raise ValueError("Supply two axes of sizing seeds.")
        for axis, positions in enumerate(seeds):
            positions = _real(values=positions, name="seeds")
            if positions.ndim != 1 or np.any(abs(positions) > lengths[axis] / 2):
                raise ValueError("Seeds must lie in the domain.")
            for coordinate in positions:
                sizes[abs(points[:, axis] - coordinate) < spacing] *= 0.85
        sizes = np.maximum(sizes, np.min(local) / 4)
    regions = {"background": (border[0] + np.min(clearance) * 0.25)}
    regions.update({f"inclusion{i}": point for i, point in enumerate(origins)})
    points, cells, labels = fill_planar(points=points, segments=np.vstack(segments), spacing=sizes, regions=regions, max_cells=max_triangles)
    space = FunctionSpace._from_native(space=_native.Space(points, cells, labels, tuple(regions)))
    return curve_inclusions(space=space, centers=origins, radii=axes) if curved else space


def curve_inclusions(*, space, centers, radii) -> FunctionSpace:
    """Fit shared quadratic edge nodes to labelled ellipse interfaces.

    Parameters
    ----------
    space : FunctionSpace
        Linear triangular inclusion mesh with exterior label 0.
    centers, radii : array_like, shape (N, 2)
        Centers and positive semiaxes in metres in order of labels 1 through N.

    Returns
    -------
    FunctionSpace
        Six-node triangles in the original cell order. Only material interfaces
        move. Unmatched endpoints or invalid mapped elements raise ValueError.
    """
    centers = _magnitude(centers, "m")
    radii = _magnitude(radii, "m")
    origins = _real(values=centers, name="centers")
    axes = _real(values=radii, name="radii")
    if space.order != 1 or space.points.shape[1] != 2 or origins.ndim != 2 or origins.shape[1] != 2 or not len(origins) or axes.shape != origins.shape or np.any(axes <= 0) or not np.array_equal(np.unique(space.cell_labels), np.arange(len(axes) + 1)):
        raise ValueError("Expected a linear mesh with one label per ellipse and background.")
    elevated = space.quadratic()
    cells = elevated.cells
    edges = cells[:, 3:].ravel()
    labels = np.repeat(space.cell_labels, 3)
    low = np.full(len(elevated.points), len(axes) + 1)
    high = np.zeros_like(low)
    np.minimum.at(low, edges, labels)
    np.maximum.at(high, edges, labels)
    rows, cols = np.nonzero((high[edges] > low[edges]).reshape(-1, 3) & (space.cell_labels[:, None] > 0))
    nodes = cells[rows, 3 + cols]
    region = high[nodes] - 1
    if np.any(low[nodes] != 0) or len(np.unique(region)) != len(axes):
        raise ValueError("Expected isolated ellipse interfaces.")
    vertices = cells[rows[:, None], (cols[:, None] + [0, 1]) % 3]
    relative = (space.points[vertices] - origins[region, None]) / axes[region, None]
    if not np.allclose(np.linalg.norm(relative, axis=2), 1, rtol=0, atol=1e-8):
        raise ValueError("Interface endpoints do not match the ellipse.")
    direction = relative.mean(axis=1)
    norm = np.linalg.norm(direction, axis=1)
    if np.any(norm < 1e-10):
        raise ValueError("Refine diametrically opposed ellipse endpoints.")
    points = elevated.points.copy()
    points[nodes] = origins[region] + axes[region] * direction / norm[:, None]
    return FunctionSpace._from_native(space=_native.Space(points, cells, space.cell_labels, tuple(space.region_names)))
