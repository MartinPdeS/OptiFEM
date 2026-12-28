"""Checked meshing of disjoint and face-bonded OCC assemblies."""

from collections import defaultdict
from dataclasses import dataclass, field
from math import ceil, isfinite, sqrt
from numbers import Integral, Real

import numpy as np

from .cad_bounds import _check_limits, bound_face_distance
from .cad_contacts import boolean_guard
from .cad_projection import distance_query, spline_distances, surface_parameters
from .mesh_checks import _facets, validate_mesh
from .space import FunctionSpace


@dataclass(frozen=True)
class PartCheck:
    """Volumes in cubic metres. The surface count includes bonded faces."""

    cad_volume: float
    mesh_volume: float
    relative_error: float
    tetrahedra: int
    surface_triangles: int
    worst_face_area_error: float
    sampled_deviation: float
    deviation_bound_m: float | None = None


@dataclass(frozen=True)
class CheckedAssembly:
    """Accepted native space and checks, independent of the live CAD model."""

    space: FunctionSpace
    parts: dict[str, PartCheck]
    contact_areas: dict[tuple[str, str], float]
    minimum_ratio: float
    intersections_checked: bool = False


def _links(mesh, expected):
    # At every shared vertex, all parts must be connected by common facets
    # incident there. A legitimate four-part junction can include diagonal
    # pairs that meet only at an edge, provided the face links join them.
    faces, _, _, counts, pairs = _facets(mesh.cells)
    labels = mesh.cell_labels
    owners = labels[pairs]
    change = owners[:, 0] != owners[:, 1]
    interface = faces[counts == 2][change]
    owners = owners[change]
    xyz = mesh.points[interface]
    area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
    names = mesh.region_names
    actual = defaultdict(float)
    edges = defaultdict(list)
    for face, (a, b), size in zip(interface, owners, area, strict=True):
        key = tuple(sorted((names[a], names[b])))
        actual[key] += float(size)
        for node in face:
            edges[node].append((a, b))
    # Enumerate shared vertices independently of the face contacts.
    membership = np.unique(np.column_stack((mesh.cells.ravel(), np.repeat(labels, 4))), axis=0)
    shared = np.flatnonzero(membership[1:, 0] == membership[:-1, 0])
    for index in shared:
        node, a = membership[index]
        b = membership[index + 1, 1]
        visited = {a}
        pending = [a]
        while pending:
            current = pending.pop()
            for u, v in edges.get(node, ()):
                if current in (u, v):
                    other = v if current == u else u
                    if other not in visited:
                        visited.add(other)
                        pending.append(other)
        if b not in visited:
            raise ValueError(f"Point or edge contact at node {node} between {names[a]} and {names[b]}. Separate the parts or provide a finite bonded face.")
    if set(actual) != expected:
        raise ValueError(f"Bonded faces differ from the requested assembly. Unexpected {sorted(set(actual) - expected)}, missing {sorted(expected - set(actual))}. Check clearance and CAD units.")
    return dict(actual)


class GenerationFailure(ValueError):
    """The OCC/Gmsh generation stage stopped before validation."""


class FitRejected(ValueError):
    """Geometry misses a tolerance. Only numerical summaries are retained."""

    def __init__(self, message, history, quality_retries=()):
        super().__init__(message)
        self.history = tuple(history)
        self.quality_retries = tuple(quality_retries)


def _surface(cad, tag, node_ids, coordinates, max_deviation, witness_error_m):
    # Compare each CAD surface element with the boundary of the volume
    # elements in the original Gmsh node numbering, including void walls.
    model = cad.model
    types, _, blocks = model.mesh.getElements(3, tag)
    if list(types) != [4] or not len(blocks[0]):
        raise ValueError(f"Solid {tag} has no complete linear tetrahedron block.")
    cells = np.asarray(blocks[0]).reshape(-1, 4)
    faces, _, _, counts, _ = _facets(cells)
    boundary = faces[counts == 1]
    triangles = []
    area_error = deviation = 0.0
    bound = None
    for _, face in model.getBoundary([(3, tag)], oriented=False):
        kinds, _, nodes = model.mesh.getElements(2, face)
        if list(kinds) != [2] or not len(nodes[0]):
            raise ValueError(f"Missing surface triangles on CAD face {face} of solid {tag}.")
        block = np.asarray(nodes[0]).reshape(-1, 3)
        triangles.append(block)
        exact = cad.occ.getMass(2, face)
        if not 0 < exact < np.inf:
            raise ValueError(f"Unresolved CAD area at face {face}.")
        distance = distance_query(model, face)
        uv = surface_parameters(model, face)
        area = 0.0
        for start in range(0, len(block), 4096):
            xyz = coordinates[np.searchsorted(node_ids, block[start : start + 4096])]
            area += np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1).sum() / 2
            # Query only the owning face. A neighboring wall would give
            # deceptively small distances across a narrow clearance.
            # Shared edge midpoints on this face need only one projection.
            ids = block[start : start + 4096]
            edges = np.unique(np.sort(ids[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
            midpoints = coordinates[np.searchsorted(node_ids, edges)].mean(axis=1)
            samples = np.vstack((xyz.mean(axis=1), midpoints))
            d = distance(samples) if uv is None else spline_distances(model, face, uv, ids, edges, samples, distance)
            deviation = max(deviation, float(d.max()) * cad.unit)
        area_error = max(area_error, float(abs(area / exact - 1)))
        if witness_error_m is not None:
            triangles_m = coordinates[np.searchsorted(node_ids, block)] * cad.unit
            estimate = bound_face_distance(cad=cad, face=face, triangles_m=triangles_m, max_deviation=max_deviation, witness_error_m=witness_error_m)
            bound = max(bound or 0.0, estimate.upper_m)
    if not triangles:
        raise ValueError(f"Solid {tag} has no boundary.")
    surface = np.sort(np.vstack(triangles), axis=1)
    if not np.array_equal(boundary, surface[np.lexsort(surface.T)]):
        raise ValueError(f"Boundary of solid {tag} does not match the CAD surface triangulation.")
    return len(boundary), area_error, deviation, bound


def checked_cad_mesh(
    *,
    cad,
    regions,
    spacing,
    contacts=(),
    volume_rtol=0.01,
    face_rtol=None,
    max_deviation=None,
    minimum_ratio=0.0,
    max_cells=1000000,
    curvature=24,
    sizes=None,
    gap_intervals=None,
    local_gaps=False,
    workers=1,
    intersections=False,
    strict=False,
    witness_error_m=None,
    trim_intervals=None,
    face_size=None,
    profile_intervals=None,
    rim_ratio=None,
    boolean_tolerance_m=None,
    optimize_passes=0,
    _quality_retries=(),
):
    """Mesh one solid per named part, requiring exactly the declared face bonds.

    Call in a fresh CAD context after construction or import. Spacing and
    local sizes use model units. Use local_gaps with gap_intervals to
    concentrate sizing near opposing faces. All volume and contact reports use SI.
    The cell limit is checked after Gmsh generation and before native assembly.
    Exact nonlocal cell checks are expensive and optional on trusted geometry.
    Strict mode forces intersections and a conditional, one-sided bound on
    every triangle to its own trimmed face. Supply max_deviation and the
    CAD witness error allowance witness_error_m, both in metres. See
    cad_bounds.bound_face_distance for assumptions and work limits.
    Nonzero optimize_passes applies constrained interior smoothing and flips
    to the returned space. The Gmsh session retains the original mesh.
    """
    if type(strict) is not bool or (not strict and witness_error_m is not None):
        raise ValueError("Use strict=True to request bounded CAD verification.")
    if strict:
        _check_limits(max_deviation, witness_error_m)
    if type(optimize_passes) is not int or not 0 <= optimize_passes <= 10:
        raise ValueError("Choose zero to ten optimization passes.")
    if not regions or any(not isinstance(n, str) or not n.strip() or n == "background" or "\x00" in n for n in regions):
        raise ValueError("Provide unique nonempty part names distinct from background.")
    tags = {}
    for name, group in regions.items():
        if len(group) != 1 or isinstance(group[0], bool) or not isinstance(group[0], Integral):
            raise ValueError(f"Assign one solid to {name}. Give disconnected parts separate names.")
        tags[name] = int(group[0])
    bonds = set()
    for pair in contacts:
        if isinstance(pair, str) or len(pair) != 2 or not set(pair) <= tags.keys() or len(set(pair)) != 2:
            raise ValueError("Declare face contacts as pairs of distinct part names.")
        bonds.add(tuple(sorted(pair)))
    if isinstance(max_cells, bool) or not isinstance(max_cells, Integral) or max_cells < 1 or type(intersections) is not bool:
        raise ValueError("Check max_cells and intersections.")
    intersections = intersections or strict
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in (volume_rtol, minimum_ratio, spacing)) or not 0 < volume_rtol < 1 or not 0 <= minimum_ratio <= 1 or spacing <= 0:
        raise ValueError("Check volume_rtol, minimum_ratio and spacing.")
    for key, value in (("face_rtol", face_rtol), ("max_deviation", max_deviation)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not 0 < value < np.inf):
            raise ValueError(f"Use positive finite {key}.")
    cad.occ.synchronize()
    if len(set(tags.values())) != len(tags) or set(tags.values()) != {v for _, v in cad.model.getEntities(3)} or cad.model.getPhysicalGroups(3):
        raise ValueError("Assign each solid exactly once in a fresh context without physical volume groups.")
    reference = {n: cad.occ.getMass(3, v) * cad.unit**3 for n, v in tags.items()}
    if not all(0 < v < np.inf for v in reference.values()):
        raise ValueError("CAD has a nonpositive or nonfinite solid volume.")
    overlap = cad.interferences(groups=[[v] for v in tags.values()])
    if overlap:
        i, j, vol = overlap[0]
        raise ValueError(f"Positive overlap between {list(tags)[i]} and {list(tags)[j]} ({vol * cad.unit**3:g} m³). Cut the solids before meshing.")
    if rim_ratio is not None and (type(rim_ratio) is not int or rim_ratio < 1):
        raise ValueError("Use a positive integer rim_ratio.")
    if profile_intervals is not None and (type(profile_intervals) is not int or profile_intervals < 1):
        raise ValueError("Use a positive integer profile_intervals.")
    if trim_intervals is not None and (type(trim_intervals) is not int or trim_intervals < 1):
        raise ValueError("Use a positive integer trim_intervals.")

    if face_size is not None and not callable(face_size):
        raise ValueError("Provide a face_size callback taking a final CAD face tag.")

    def sizing(session, owner):
        return _size_fields(session, owner, spacing * session.unit, trim_intervals, _quality_retries, profile_intervals, rim_ratio, face_size)

    with boolean_guard(cad, tags, boolean_tolerance_m):
        try:
            cad.generate(regions=regions, spacing=spacing, curvature=curvature, sizes=sizes, gap_intervals=gap_intervals, local_gaps=local_gaps, workers=workers, size_fields=sizing if face_size is not None or rim_ratio or profile_intervals or trim_intervals or _quality_retries else None)
        except Exception as exc:
            # Gmsh's Python wrapper raises a plain Exception. Preserve our
            # own typed input, topology, memory and budget failures.
            if type(exc) is not Exception:
                raise
            raise GenerationFailure(f"Gmsh generation failed: {exc}") from exc
    count = len(cad.model.mesh.getElementsByType(4)[0])
    if not count:
        raise GenerationFailure("Gmsh produced no volume elements.")
    if not 0 < count <= max_cells:
        raise ValueError(f"Generated {count} tetrahedra, expected 1 to {max_cells}. Check spacing and gap sizing.")
    node_ids, coords, _ = cad.model.mesh.getNodes()
    perm = np.argsort(node_ids)
    node_ids = np.asarray(node_ids)[perm]
    coords = np.asarray(coords).reshape(-1, 3)[perm]
    surface = {}
    for dim, group in cad.model.getPhysicalGroups(3):
        name = cad.model.getPhysicalName(dim, group)
        solids = cad.model.getEntitiesForPhysicalGroup(dim, group)
        if name not in tags or name in surface or len(solids) != 1:
            raise ValueError(f"Unexpected or fragmented CAD part {name}.")
        tag = int(solids[0])
        mass = cad.occ.getMass(3, tag) * cad.unit**3
        if not np.isclose(mass, reference[name], rtol=1e-7, atol=0):
            raise ValueError(f"CAD fragmentation changed the volume of {name}. Check tolerances or overlaps.")
        surface[name] = _surface(cad, tag, node_ids, coords, max_deviation, witness_error_m)
    if surface.keys() != tags.keys():
        raise ValueError("CAD part labels changed during fragmentation.")
    from .meshes import from_gmsh

    mesh = from_gmsh(model=cad.model, scale=cad.unit)
    if len(mesh.cells) != count or np.any(mesh.cell_labels == 0):
        raise ValueError("Unassigned or missing tetrahedra.")
    validate_mesh(points=mesh.points, cells=mesh.cells, require_positive=True, intersections=intersections)
    areas = _links(mesh, bonds)
    if optimize_passes:
        from .constrained_quality import optimize_constrained

        mesh = optimize_constrained(mesh=mesh, max_cells=max_cells, passes=optimize_passes, intersections=intersections)
        if _links(mesh, bonds).keys() != areas.keys():
            raise ValueError("Optimization changed contacts.")
    quality = mesh.quality_report()["minimum"]
    if not np.isfinite(quality) or quality < minimum_ratio:
        raise ValueError(f"Minimum mean ratio {quality:g} below {minimum_ratio:g}. Inspect slivers or local sizing.")
    checks = {}
    volumes = np.bincount(mesh.cell_labels, weights=mesh.measures)
    counts = np.bincount(mesh.cell_labels)
    for name, volume in reference.items():
        i = mesh.region_names.index(name)
        error = abs(volumes[i] / volume - 1)
        checks[name] = PartCheck(volume, float(volumes[i]), float(error), int(counts[i]), *surface[name])
    failures = []
    for name, part in checks.items():
        if strict and (part.deviation_bound_m is None or not part.deviation_bound_m <= max_deviation):
            failures.append(f"Could not certify trimmed face deviation for {name}. Upper bound {part.deviation_bound_m} m, requested {max_deviation:g} m.")
        for label, value, limit in (("Volume error", part.relative_error, volume_rtol), ("Face area error", part.worst_face_area_error, face_rtol), ("Sampled deviation (m)", part.sampled_deviation, max_deviation)):
            if not np.isfinite(value):
                raise ValueError(f"Nonfinite {label} for {name}.")
            if limit is not None and value > limit:
                failures.append(f"{label} for {name} is {value:.5g}, above {limit:.5g}.")
    if failures:
        raise FitRejected(" ".join(failures) + " Increase curvature resolution or reduce local spacing.", [checks])
    return CheckedAssembly(mesh, checks, areas, float(quality), intersections)


@dataclass(frozen=True)
class QualityRetry:
    """Rejected mesh and proposed spherical size fields in SI units."""

    pass_number: int
    minimum_ratio: float
    failed_cells: int
    centers_m: tuple[tuple[float, float, float], ...]
    radii_m: tuple[float, ...]
    sizes_m: tuple[float, ...]


def _quality_retry(space, target, spacing, number):
    quality = space.cell_quality
    bad = np.flatnonzero(quality < target)
    # Bound field count per pass. Sort by ratio, then original cell index.
    worst = bad[np.argsort(quality[bad], kind="stable")[:16]]
    xyz = space.points[space.cells[worst]]
    diameter = np.linalg.norm(xyz[:, :, None] - xyz[:, None, :], axis=3).max(axis=(1, 2))
    return QualityRetry(
        number,
        float(quality[worst[0]]),
        len(bad),
        tuple(tuple(map(float, c)) for c in xyz.mean(axis=1)),
        tuple(map(float, 1.25 * diameter)),
        tuple(map(float, np.minimum(spacing * 0.5, diameter * 0.25))),
    )


@dataclass(frozen=True)
class ImportedFit:
    """Final verified mesh and part diagnostics for each attempted curvature."""

    result: CheckedAssembly
    history: tuple[dict[str, PartCheck], ...]
    curvature: int
    curvature_history: tuple[int, ...] = ()
    quality_retries: tuple[QualityRetry, ...] = ()
    boundaries: dict[str, np.ndarray] = field(default_factory=dict)
    generation_failures: tuple[tuple[int, float, str], ...] = ()
    spacing_history_m: tuple[float, ...] = ()


def _size_fields(cad, owner, spacing, intervals, retries, profile=None, rim_ratio=None, face_size=None):
    """Use final topology, including patches created by partial contact."""
    fields = cad.model.mesh.field
    limits = []
    faces = set()
    if intervals is not None:
        for solid in owner:
            faces.update(t for _, t in cad.model.getBoundary([(3, solid)], combined=False, oriented=False))
    for tag in sorted(faces):
        if cad.model.getType(2, tag) != "Plane":
            continue
        edges = cad.model.getBoundary([(2, tag)], combined=False, oriented=False)
        if all(cad.model.getType(d, t) == "Line" for d, t in edges):
            continue
        size = sqrt(cad.occ.getMass(2, tag) * cad.unit**2) / intervals
        if size >= spacing:
            continue
        if size / cad.unit < 1e-7:
            raise ValueError(f"Trim spacing below CAD tolerance on face {tag}. Check units or reduce trim_intervals.")
        field = fields.add("Constant")
        fields.setNumber(field, "VIn", size / cad.unit)
        fields.setNumber(field, "VOut", spacing / cad.unit)
        fields.setNumber(field, "IncludeBoundary", 1)
        fields.setNumbers(field, "SurfacesList", [tag])
        limits.append(field)
    if face_size is not None:
        patches = {t for solid in owner for _, t in cad.model.getBoundary([(3, solid)], combined=False, oriented=False)}
        for tag in sorted(patches):
            step = face_size(tag)
            if step is None:
                continue
            if isinstance(step, bool) or not isinstance(step, Real) or not 1e-7 <= step <= spacing / cad.unit:
                raise ValueError(f"Invalid face_size on face {tag}. Use model units and do not exceed bulk spacing.")
            field = fields.add("Constant")
            fields.setNumber(field, "VIn", step)
            fields.setNumber(field, "VOut", spacing / cad.unit)
            fields.setNumber(field, "IncludeBoundary", 1)
            fields.setNumbers(field, "SurfacesList", [tag])
            limits.append(field)
    if profile:
        patches = {t for solid in owner for _, t in cad.model.getBoundary([(3, solid)], combined=False, oriented=False)}
        for tag in sorted(patches):
            kind = cad.model.getType(2, tag)
            if kind not in ("Cone", "Surface of Revolution"):
                continue
            lo, hi = cad.model.getParametrizationBounds(2, tag)
            uv = np.linspace(lo, [lo[0], hi[1]], 9)
            points = cad.model.getValue(2, tag, uv.ravel()).reshape(-1, 3)
            # Sample the meridian, independent of the much longer outer
            # circumference. Use extra resolution across conical transitions.
            step = np.linalg.norm(np.diff(points, axis=0), axis=1).sum() / profile
            if kind == "Cone":
                step *= 0.35
            if not 1e-7 <= step < np.inf:
                raise ValueError(f"Unresolved profile spacing at face {tag}. Check units or reduce profile_intervals.")
            if step * cad.unit >= spacing:
                continue
            field = fields.add("Constant")
            fields.setNumber(field, "VIn", step)
            fields.setNumber(field, "VOut", spacing / cad.unit)
            fields.setNumber(field, "IncludeBoundary", 1)
            fields.setNumbers(field, "SurfacesList", [tag])
            limits.append(field)
    if rim_ratio:
        # Hydraulic half-diameter approaches the width of a thin planar rim.
        # Grade away from both contours to avoid slivers on adjacent faces.
        patches = {t for solid in owner for _, t in cad.model.getBoundary([(3, solid)], combined=False, oriented=False)}
        maximum = spacing / cad.unit
        for tag in sorted(patches):
            if cad.model.getType(2, tag) != "Plane":
                continue
            edges = [e for _, e in cad.model.getBoundary([(2, tag)], oriented=False)]
            if len(edges) < 6:
                continue
            perimeter = sum(cad.occ.getMass(1, e) for e in edges)
            if not 0 < perimeter < np.inf:
                raise ValueError(f"Unresolved perimeter at face {tag}.")
            size = rim_ratio * 2 * cad.occ.getMass(2, tag) / perimeter
            if not 1e-7 <= size < np.inf or perimeter / size > 100000:
                raise ValueError(f"Unresolved rim spacing at face {tag}. Check units or increase rim_ratio.")
            if size >= maximum:
                continue
            distance = fields.add("Distance")
            fields.setNumbers(distance, "CurvesList", edges)
            fields.setNumber(distance, "Sampling", 150)
            threshold = fields.add("Threshold")
            for key, value in dict(InField=distance, SizeMin=size, SizeMax=maximum, DistMin=size, DistMax=1.6 * maximum).items():
                fields.setNumber(threshold, key, value)
            limits.append(threshold)
    for retry in retries:
        for center, radius, size in zip(retry.centers_m, retry.radii_m, retry.sizes_m, strict=True):
            if size / cad.unit < 1e-7:
                raise ValueError(f"Local quality target below CAD tolerance near {center} m. Check units.")
            field = fields.add("Ball")
            for axis, value in zip("XYZ", center, strict=True):
                fields.setNumber(field, axis + "Center", value / cad.unit)
            fields.setNumber(field, "Radius", radius / cad.unit)
            fields.setNumber(field, "Thickness", radius / cad.unit)
            fields.setNumber(field, "VIn", size / cad.unit)
            fields.setNumber(field, "VOut", spacing / cad.unit)
            limits.append(field)
    return limits


def fit_imported_cad(
    *,
    path,
    spacing,
    part_names=None,
    selections=None,
    contacts=(),
    unit=1e-3,
    volume_rtol=0.01,
    face_rtol=0.01,
    max_deviation=None,
    curvature=16,
    max_passes=3,
    max_cells=1000000,
    minimum_ratio=0.0,
    gap_intervals=None,
    local_gaps=False,
    intersections=False,
    strict=False,
    witness_error_m=None,
    retry="double",
    trim_intervals=None,
    profile_intervals=None,
    rim_ratio=None,
    repair_quality=False,
    boolean_tolerance_m=None,
    recover_generation=False,
    optimize_passes=0,
):
    """Refit from a fresh import after a measured miss or recoverable generation failure.

    Supply saved selections or names in checked_import tag order. Reopening the exact same
    bytes must reproduce the original part signatures. Spacing and
    max_deviation are both in metres in this file-based API.
    """
    from .cad_import import checked_import
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from .cad_selections import mesh_selections, _validate
    from copy import deepcopy

    if (part_names is None) == (selections is None):
        raise ValueError("Provide either part_names or saved selections.")
    if selections is not None:
        selections = deepcopy(selections)
        _validate(selections)
        part_names = selections["parts"]
    if isinstance(part_names, str):
        raise ValueError("Provide a sequence of unique part names.")
    if retry not in ("double", "measured", "balanced", "profile"):
        raise ValueError("Use retry='double', 'measured', 'balanced' or 'profile'.")
    resolutions = []
    spacings = []
    repairs = []
    failures = []
    if type(recover_generation) is not bool:
        raise ValueError("Use a boolean recover_generation.")
    names = tuple(part_names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Provide unique part names in import order.")
    if type(max_passes) is not int or not 1 <= max_passes <= 10 or type(curvature) is not int or curvature < 4:
        raise ValueError("Use 1 to 10 passes and at least four curvature segments.")
    if isinstance(spacing, bool) or not isinstance(spacing, Real) or not 0 < spacing < np.inf:
        raise ValueError("Provide positive finite spacing in metres.")
    if type(repair_quality) is not bool or (repair_quality and (isinstance(minimum_ratio, bool) or not isinstance(minimum_ratio, Real) or not 0 < minimum_ratio <= 1)):
        raise ValueError("Use repair_quality=True with a minimum_ratio in (0, 1].")
    if rim_ratio is not None and (type(rim_ratio) is not int or rim_ratio < 1):
        raise ValueError("Use a positive integer rim_ratio.")
    if profile_intervals is not None and (type(profile_intervals) is not int or profile_intervals < 1):
        raise ValueError("Use a positive integer profile_intervals.")
    if trim_intervals is not None and (type(trim_intervals) is not int or trim_intervals < 1):
        raise ValueError("Use a positive integer trim_intervals.")
    bonds = tuple(tuple(pair) for pair in contacts)
    history = []
    source = Path(path)
    with TemporaryDirectory() as folder:
        # Keep retries independent of later edits to the source file.
        snapshot = Path(folder) / ("input" + source.suffix)
        snapshot.write_bytes(source.read_bytes())
        for i in range(max_passes):
            resolutions.append(curvature)
            spacings.append(float(spacing))
            with checked_import(path=snapshot, unit=unit) as model:
                if len(names) != len(model.tags):
                    raise ValueError(f"Expected {len(names)} parts but imported {len(model.tags)}.")
                if not i:
                    original = model.after
                elif model.after != original:
                    raise ValueError("Import changed part signatures. Check component identities.")
                regions = {name: [tag] for name, tag in zip(names, model.tags, strict=True)}
                try:
                    options = dict(
                        trim_intervals=trim_intervals,
                        profile_intervals=profile_intervals,
                        rim_ratio=rim_ratio,
                        boolean_tolerance_m=boolean_tolerance_m,
                        optimize_passes=optimize_passes,
                        _quality_retries=repairs,
                        spacing=spacing / unit,
                        contacts=bonds,
                        volume_rtol=volume_rtol,
                        face_rtol=face_rtol,
                        max_deviation=max_deviation,
                        curvature=curvature,
                        max_cells=max_cells,
                        minimum_ratio=0.0 if repair_quality else minimum_ratio,
                        gap_intervals=gap_intervals,
                        local_gaps=local_gaps,
                        intersections=intersections,
                        strict=strict,
                        witness_error_m=witness_error_m,
                    )
                    if selections is None:
                        result = checked_cad_mesh(cad=model.cad, regions=regions, **options)
                        boundaries = {}
                    else:
                        result, boundaries = mesh_selections(imported=model, selections=selections, **options)
                except GenerationFailure as error:
                    if not recover_generation:
                        raise
                    failures.append((i + 1, float(spacing), str(error)))
                    if i + 1 == max_passes:
                        raise GenerationFailure(f"Exhausted {max_passes} passes. {error}") from error
                    # Discard the failed OCC model. The next pass verifies
                    # its original signatures and rebinds all selections.
                    spacing *= 0.75
                    curvature = ceil(1.25 * curvature)
                except FitRejected as error:
                    history.extend(error.history)
                    if i + 1 == max_passes:
                        raise FitRejected(f"CAD fit exhausted {max_passes} passes. {error}", history, repairs) from error
                    if retry == "profile" and profile_intervals is None and face_rtol is not None and any(p.worst_face_area_error > face_rtol for p in history[-1].values()) and any(model.cad.model.getType(2, tag) in ("Cone", "Surface of Revolution") for _, tag in model.cad.model.getEntities(2)):
                        # A short meridian often controls area accuracy. Do not
                        # drive every fillet to a finer angular resolution first.
                        profile_intervals = 3
                        trim_intervals = max(6, trim_intervals or 0)
                        curvature = max(21, curvature)
                        spacing *= 0.24
                    elif retry in ("balanced", "profile") and len(history) == 1 and max(p.relative_error for p in history[-1].values()) > volume_rtol:
                        # Large-radius caps can be underresolved even when
                        # small cylindrical features meet curvature targets.
                        # Try a smaller bulk size before multiplying the
                        # cost of all tightly curved fillets and leads.
                        miss = max(p.relative_error for p in history[-1].values()) / volume_rtol
                        spacing /= min(4.0, max(2.0, 1.8 * sqrt(miss)))
                    elif retry == "double":
                        curvature *= 2
                    else:
                        # Chord errors are approximately quadratic in angular step.
                        # Use the worst normalized miss and recheck all constraints.
                        worst = max(value / float(limit) for part in history[-1].values() for value, limit in ((part.relative_error, volume_rtol), (part.worst_face_area_error, face_rtol), (max(part.sampled_deviation, part.deviation_bound_m or 0.0), max_deviation)) if limit is not None)
                        curvature = ceil(curvature * min(2.0, max(1.25, sqrt(1.1 * worst))))
                else:
                    history.append(result.parts)
                    if result.minimum_ratio >= minimum_ratio:
                        return ImportedFit(result, tuple(history), curvature, tuple(resolutions), tuple(repairs), boundaries, tuple(failures), tuple(spacings))
                    # Only geometry-verified meshes can propose a new size field.
                    step = _quality_retry(result.space, minimum_ratio, spacing, i + 1)
                    if retry == "profile" and rim_ratio is None:
                        rim_ratio = 28
                    repairs.append(step)
                    del result
                    if i + 1 == max_passes:
                        raise FitRejected(f"CAD fit exhausted {max_passes} passes. {step.failed_cells} cells below {minimum_ratio:g}. Worst mean ratio {step.minimum_ratio:g} near {step.centers_m[0]} m.", history, repairs)
