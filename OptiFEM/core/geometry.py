"""Optional OpenCASCADE solids and conforming tetrahedra through Gmsh."""

from pathlib import Path
from threading import Lock
from tempfile import TemporaryDirectory
import numpy as np


_session = Lock()


class CAD:
    """Own a temporary Gmsh session for constructing and meshing solids.

    Parameters
    ----------
    unit : float
        Metres per model unit. Coordinates and lengths use model units
        throughout the context, including STEP exchange. The default
        represents one micrometre. The generated mesh uses model units.
        Use an independent process when another Gmsh session is active.
    """

    def __init__(self, *, unit=1e-6):
        if not 0 < unit < np.inf:
            raise ValueError("Provide a positive model unit")
        self.unit = unit

    def __enter__(self):
        """Start the optional modeller without changing a caller's live model."""
        try:
            import gmsh
        except ImportError as error:
            raise ImportError("Install Scientific-CAD[gmsh] for OpenCASCADE sessions.") from error

        if not _session.acquire(blocking=False):
            raise RuntimeError("CAD session already active")
        owned = False
        try:
            if gmsh.isInitialized():
                raise RuntimeError("Close the existing Gmsh session first")
            gmsh.initialize(readConfigFiles=False, interruptible=False)
            owned = True
            gmsh.option.setNumber("General.Terminal", 0)
            self.gmsh = gmsh
            self.model = gmsh.model
            self.model.add("Scientific-CAD")
            self.occ = self.model.occ
            return self
        except BaseException:
            if owned:
                gmsh.finalize()
            _session.release()
            raise

    def __exit__(self, *exc):
        """Free the current model after exporting the independent mesh."""
        try:
            self.gmsh.finalize()
        finally:
            _session.release()

    def wire(self, *, points, closed=False):
        """Join ordered 3D points by straight segments, returning an OCC wire."""
        xyz = np.asarray(points)
        if xyz.dtype.kind not in "iuf" or not np.isfinite(xyz).all():
            raise ValueError("Provide real finite coordinates")
        xyz = xyz.astype(float, copy=False)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2 + int(closed) or np.any(np.linalg.norm(np.diff(xyz, axis=0), axis=1) == 0):
            raise ValueError("Provide distinct successive 3D points")
        ids = [self.occ.addPoint(*point) for point in xyz]
        if closed:
            ids.append(ids[0])
        return self.occ.addWire([self.occ.addLine(a, b) for a, b in zip(ids, ids[1:])], checkClosed=closed)

    def profile(self, *, points, holes=()):
        """Return a planar OCC surface with optional interior polygon loops."""
        wires = [self.wire(points=loop, closed=True) for loop in (points, *holes)]
        return self.occ.addPlaneSurface(wires)

    def sweep(self, *, surface, path):
        """Sweep a transverse profile along a 3D polyline and return solid tags."""
        wire = self.wire(points=path)
        return [v for dim, v in self.occ.addPipe([(2, surface)], wire, "DiscreteTrihedron") if dim == 3]

    def revolve(self, *, surface, origin=(0, 0, 0), axis=(0, 0, 1), angle=2 * np.pi):
        """Revolve a profile around an axis by an angle in radians."""
        return [v for d, v in self.occ.revolve([(2, surface)], *origin, *axis, angle) if d == 3]

    def extrude(self, *, surface, vector):
        """Extrude a planar surface along the supplied vector."""
        return [v for d, v in self.occ.extrude([(2, surface)], *vector) if d == 3]

    def combine(self, *, first, second, operation):
        """Consume two solid lists by union, difference or intersection."""
        methods = {"union": self.occ.fuse, "difference": self.occ.cut, "intersection": self.occ.intersect}
        if operation not in methods or not first or not second:
            raise ValueError("Select two nonempty operands and a Boolean operation")
        result, _ = methods[operation]([(3, v) for v in first], [(3, v) for v in second])
        return [v for d, v in result if d == 3]

    def pattern(self, *, solids, count, step=(0, 0, 0), angle=0, origin=(0, 0, 0), axis=(0, 0, 1)):
        """Return originals plus translated or rotated copies with angular step in radians."""
        if type(count) is not int or count < 1 or (count > 1 and not angle and not np.any(step)):
            raise ValueError("Provide distinct pattern positions")
        result = list(solids)
        for i in range(1, count):
            copy = self.occ.copy([(3, v) for v in solids])
            if angle:
                self.occ.rotate(copy, *origin, *axis, i * angle)
            self.occ.translate(copy, *(i * np.asarray(step)))
            result.extend(v for d, v in copy if d == 3)
        return result

    def bevel(self, *, solids, edges, size, faces=None):
        """Fillet selected OCC edges or chamfer them against corresponding faces."""
        if not 0 < size < np.inf or not edges:
            raise ValueError("Specify edges and a positive bevel size")
        result = self.occ.fillet(solids, edges, [size]) if faces is None else self.occ.chamfer(solids, edges, faces, [size])
        return [v for d, v in result if d == 3]

    def contact_areas(self, *, groups):
        """Return (part i, part j, area in squared model units) for face contacts.

        Fragment temporary copies so partial patches are counted once.
        Positive-volume overlaps, edge and point contacts are excluded.
        Each part must have disjoint solid interiors.
        """
        parts = [(i, tag) for i, group in enumerate(groups) for tag in group]
        if any(not group for group in groups) or len({v for _, v in parts}) != len(parts):
            raise ValueError("Assign each solid to one nonempty part.")
        if len(groups) < 2:
            return []
        copies = self.occ.copy([(3, v) for _, v in parts])
        temporary = copies
        try:
            temporary, mapping = self.occ.fragment(copies[:1], copies[1:])
            self.occ.synchronize()
            owners = {}
            for (i, _), pieces in zip(parts, mapping, strict=True):
                for dim, tag in pieces:
                    if dim == 3:
                        owners.setdefault(tag, set()).add(i)
            overlap = set()
            faces = {}
            for tag, labels in owners.items():
                if len(labels) > 1:
                    overlap.update((i, j) for i in labels for j in labels if i < j)
                    continue
                for _, face in self.model.getBoundary([(3, tag)], oriented=False):
                    faces.setdefault(face, set()).update(labels)
            areas = {}
            for face, labels in faces.items():
                pair = tuple(sorted(labels))
                if len(pair) == 2 and pair not in overlap:
                    areas[pair] = areas.get(pair, 0.0) + self.occ.getMass(2, face)
            return [(i, j, area) for (i, j), area in sorted(areas.items()) if area > 0]
        finally:
            self.occ.remove(temporary, recursive=True)
            self.occ.synchronize()

    def simplify(self, *, solid, diameter, max_fraction=0.001, protected=()):
        """Remove small cylindrical features subject to a relative volume budget.

        Parameters
        ----------
        solid : int
            Solid to replace only on successful simplification.
        diameter : float
            Maximum diameter in model units for complete axis-aligned cylinders.
        max_fraction : float
            Maximum fractional volume change allowed per part.
        protected : iterable of int
            Faces whose signatures must survive. Protect critical ports and holes.

        Returns
        -------
        int
            Replacement tag or the unchanged input when no candidates exist.
        """
        if not 0 < diameter < np.inf or not 0 < max_fraction < 1:
            raise ValueError("Check feature diameter and volume allowance.")
        self.occ.synchronize()
        protected = set(protected)
        signatures = [self.face_signature(solid=solid, face=f) for f in protected]
        selected = []
        for _, face in self.model.getBoundary([(3, solid)], oriented=False):
            if face in protected or self.model.getType(2, face) != "Cylinder":
                continue
            # Partial cylinders include fillets and trimmed patches. A small
            # bounding box alone does not establish a small cylinder diameter.
            low, high = self.model.getParametrizationBounds(2, face)
            if not np.isclose(high[0] - low[0], 2 * np.pi, rtol=1e-8):
                continue
            center = (high + low) / 2
            radial, axial = np.array(self.model.getDerivative(2, face, center)).reshape(2, 3)
            if np.max(abs(axial)) >= (1 - 1e-10) * np.linalg.norm(axial) and 2 * np.linalg.norm(radial) <= diameter:
                selected.append(face)
        if not selected:
            return solid
        result = self.occ.defeature([solid], selected, removeVolume=False)
        try:
            if len(result) != 1 or result[0][0] != 3:
                raise ValueError("No unique simplified solid.")
            tag = result[0][1]
            change = abs(self.occ.getMass(3, tag) / self.occ.getMass(3, solid) - 1)
            if not 0 < change <= max_fraction:
                raise ValueError("Feature removal failed or exceeded the volume allowance.")
            for signature in signatures:
                self.match_face(solid=tag, signature=signature, resized=True)
        except Exception:
            self.occ.remove([part for part in result if part != (3, solid)], recursive=True)
            raise
        self.occ.remove([(3, solid)], recursive=True)
        self.occ.synchronize()
        return tag

    def interferences(self, *, groups, minimum_volume=0.0):
        """Measure positive-volume overlaps between disjoint lists of solid tags.

        Parameters
        ----------
        groups : sequence of sequences of int
            Assembly parts. Solids within one part must have disjoint interiors.
        minimum_volume : float
            Ignore intersections up to this volume in cubed model units.

        Returns
        -------
        list of tuple
            Zero-based part indices and common volume in cubed model units.
            Face contact alone does not count. Original solid tags survive.
        """
        if not 0 <= minimum_volume < np.inf or any(not group for group in groups):
            raise ValueError("Provide nonempty parts and a finite nonnegative threshold.")
        boxes = {tag: self.occ.getBoundingBox(3, tag) for part in groups for tag in part}
        results = []
        for i, first in enumerate(groups):
            for j in range(i + 1, len(groups)):
                volume = 0.0
                for a in first:
                    for b in groups[j]:
                        if any(boxes[a][axis + 3] <= boxes[b][axis] or boxes[b][axis + 3] <= boxes[a][axis] for axis in range(3)):
                            continue
                        left = self.occ.copy([(3, a)])
                        right = self.occ.copy([(3, b)])
                        common, _ = self.occ.intersect(left, right)
                        volume += sum(self.occ.getMass(dim, tag) for dim, tag in common if dim == 3)
                        if common:
                            self.occ.remove(common, recursive=True)
                if volume > minimum_volume:
                    results.append((i, j, volume))
        return results

    def export_step(self, *, path):
        """Write all solids to a STEP file in millimetres, preserving the live model.

        Parameters
        ----------
        path : path-like
            Destination ending in .step or .stp. The STEP shape uses physical
            dimensions. Read its numeric coordinates with CAD(unit=1e-3).
            Model parameters and solver assignments are not exported.
        """
        destination = Path(path)
        if destination.suffix.lower() not in (".step", ".stp"):
            raise ValueError("Use a .step or .stp destination.")
        self.occ.synchronize()
        if not self.model.getEntities(3):
            raise ValueError("Export requires at least one solid.")
        original = self.model.getCurrent()
        with TemporaryDirectory() as folder:
            snapshot = str(Path(folder) / "geometry.brep")
            self.gmsh.write(snapshot)
            self.model.add("Scientific-CAD STEP copy")
            try:
                solids = self.occ.importShapes(snapshot, highestDimOnly=True)
                factor = self.unit * 1e3
                if factor != 1:
                    self.occ.dilate(solids, 0, 0, 0, factor, factor, factor)
                self.occ.synchronize()
                self.gmsh.write(str(destination))
            finally:
                self.model.remove()
                self.model.setCurrent(original)

    def import_step(self, *, path, tolerance=None):
        """Import STEP solids, optionally sewing and repairing at a model-unit tolerance."""
        source = Path(path)
        if source.suffix.lower() not in (".step", ".stp") or not source.is_file():
            raise ValueError("Provide a local STEP file")
        return self._import_solids(source=source, kind="step", tolerance=tolerance)

    def import_assembly(self, *, path, expected=None):
        """Read a STEP assembly using unique product paths as part identifiers.

        Parameters
        ----------
        path : path-like
            Local STEP file with named solid products.
        expected : iterable of str, optional
            Original product paths. Refuse missing, renamed or added parts
            before reusing material or boundary assignments.

        Returns
        -------
        dict
            Product path to live OCC volume tag. Multi-solid products with
            duplicate paths require explicit part bindings via import_step.
        """
        tags = self.import_step(path=path)
        self.occ.synchronize()
        parts = {self.model.getEntityName(3, tag).strip(): tag for tag in tags}
        if len(parts) != len(tags) or "" in parts:
            raise ValueError("Supply unique STEP product paths or bind solids explicitly.")
        if expected is not None and set(expected) != set(parts):
            raise ValueError("STEP products changed. Review the saved assignments.")
        return parts

    def import_iges(self, *, path, tolerance=None):
        """Read a local IGES model and optionally sew its surfaces.

        Parameters
        ----------
        path : path-like
            Local .igs or .iges file. Verify the imported model scale.
        tolerance : float, optional
            Positive sewing tolerance in model units. Sewing requires an empty model.

        Returns
        -------
        list of int
            OCC volume tags. Open shells without solids are rejected.
        """
        source = Path(path)
        if source.suffix.lower() not in (".igs", ".iges") or not source.is_file():
            raise ValueError("Provide a local IGES file")
        return self._import_solids(source=source, kind="iges", tolerance=tolerance)

    def _import_solids(self, *, source, kind, tolerance):
        """Import and optionally heal a solid exchange file."""
        if tolerance is not None and not 0 < tolerance < np.inf:
            raise ValueError("Use a positive healing tolerance")
        # OCC must sew the complete set of independent IGES faces together.
        # Healing the whole session could also change unrelated solids.
        if kind == "iges" and tolerance is not None and self.occ.getEntities():
            raise ValueError("Sew IGES surfaces in an empty CAD session.")
        parts = self.occ.importShapes(str(source), format=kind)
        if tolerance is not None:
            parts = self.occ.healShapes([] if kind == "iges" else parts, tolerance=tolerance)
        solids = [v for d, v in parts if d == 3]
        if not solids:
            raise ValueError(f"No solid volume in {kind.upper()} file")
        return solids

    def loft(self, *, profiles, ruled=False):
        """Join closed 3D polygon loops into an OCC solid in model units."""
        if len(profiles) < 2:
            raise ValueError("A loft needs two or more closed profiles")
        wires = [self.wire(points=points, closed=True) for points in profiles]
        return [v for dim, v in self.occ.addThruSections(wires, makeSolid=True, makeRuled=ruled) if dim == 3]

    def mirror(self, *, solids, normal, offset=0.0):
        """Reflect copies across the plane normal dot position plus offset equals zero."""
        vector = np.asarray(normal, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all() or not np.linalg.norm(vector) or not np.isfinite(offset):
            raise ValueError("A finite plane with a nonzero normal is required.")
        parts = self.occ.copy([(3, tag) for tag in solids])
        self.occ.mirror(parts, *vector, offset)
        return [tag for dim, tag in parts if dim == 3]

    def _face_kind(self, *, face, tolerance):
        """Recognize axis-aligned planes exported as trimmed splines."""
        kind = self.model.getType(2, face)
        if kind == "BSpline surface":
            bounds = self.model.getBoundingBox(2, face)
            if min(bounds[i + 3] - bounds[i] for i in range(3)) <= tolerance:
                return "Plane"
        return kind

    def face_signature(self, *, solid, face):
        """Record a translation-invariant geometric selection for STEP reimport.

        Parameters
        ----------
        solid, face : int
            Current OpenCASCADE volume and boundary face tags.

        Returns
        -------
        dict
            JSON-compatible surface type, area in square metres and
            centroid relative to the volume centroid in metres.
        """
        self.occ.synchronize()
        if (2, face) not in self.model.getBoundary([(3, solid)], oriented=False):
            raise ValueError("Select a face of the specified solid.")
        origin = np.asarray(self.occ.getCenterOfMass(3, solid))
        bounds = np.array(self.occ.getBoundingBox(3, solid)).reshape(2, 3)
        extent = bounds[1] - bounds[0]
        face_box = np.array(self.occ.getBoundingBox(2, face)).reshape(2, 3)
        relative = np.vstack((face_box, self.occ.getCenterOfMass(2, face)))
        return dict(kind=self._face_kind(face=face, tolerance=1e-6), area=float(self.occ.getMass(2, face)) * self.unit**2, center=((self.occ.getCenterOfMass(2, face) - origin) * self.unit).tolist(), relative=((relative - bounds[0]) / extent).tolist(), extent=(extent * self.unit).tolist())

    def match_face(self, *, solid, signature, tolerance=1e-6, resized=False):
        """Resolve a saved selection conservatively after tag changes.

        Parameters
        ----------
        solid : int
            Reimported volume tag.
        signature : dict
            Previously recorded face_signature.
        tolerance : float
            Positive centroid tolerance in model units. Area tolerance
            is this length times the square root of the saved area.
        resized : bool, optional
            Compare normalized bounds and centroids under axis-aligned
            scaling. Planar supports also require consistent scaled area.

        Returns
        -------
        int
            Unique matching tag. Reject missing or ambiguous matches.
            Rotation, scaling and shape edits may invalidate a signature.
        """
        center = np.asarray(signature["center"], dtype=float) / self.unit
        area = float(signature["area"]) / self.unit**2
        if center.shape != (3,) or not np.isfinite(center).all() or not 0 < area < np.inf or not 0 < tolerance < np.inf:
            raise ValueError("Invalid face selection or tolerance.")
        self.occ.synchronize()
        origin = np.asarray(self.occ.getCenterOfMass(3, solid))
        matches = []
        if resized:
            relative = np.asarray(signature.get("relative"), float)
            extent = np.asarray(signature.get("extent"), float)
            if relative.shape != (3, 3) or extent.shape != (3,) or not np.isfinite(relative).all() or not np.all(np.isfinite(extent) & (extent > 0)):
                raise ValueError("Record a dimension-aware face signature before resizing.")
        for _, tag in self.model.getBoundary([(3, solid)], oriented=False):
            if resized:
                candidate = self.face_signature(solid=solid, face=tag)
                scale = np.minimum(extent, candidate["extent"]) / self.unit
                if candidate["kind"] == "Plane":
                    axis = np.argmin(relative[1] - relative[0])
                    if (relative[1, axis] - relative[0, axis]) * extent[axis] / self.unit <= 2 * tolerance:
                        ratio = candidate["extent"] / extent
                        expected = area * np.prod(np.delete(ratio, axis))
                        if abs(candidate["area"] / self.unit**2 - expected) > tolerance * np.sqrt(expected):
                            continue
                if candidate["kind"] == signature["kind"] and np.max(np.abs(relative - candidate["relative"]) * scale) <= tolerance:
                    matches.append(tag)
                continue
            if self._face_kind(face=tag, tolerance=tolerance) != signature["kind"] or abs(self.occ.getMass(2, tag) - area) > tolerance * np.sqrt(area):
                continue
            if np.linalg.norm(self.occ.getCenterOfMass(2, tag) - origin - center) <= tolerance:
                matches.append(tag)
        if len(matches) != 1:
            raise ValueError("Face selection is absent or ambiguous. Select the face again.")
        return matches[0]

    def face(self, *, solid, direction, tolerance=1e-6):
        """Resolve a unique planar support face along a signed Cartesian axis.

        Store the semantic direction with the solid's name and resolve after
        edits. Fail on split, absent or ambiguous support faces.
        """
        if direction not in ("+x", "-x", "+y", "-y", "+z", "-z") or not 0 < tolerance < np.inf:
            raise ValueError("Specify a signed axis and a positive model-unit tolerance.")
        self.occ.synchronize()
        axis = "xyz".index(direction[1])
        edge = self.model.getBoundingBox(3, solid)[axis + (3 if direction[0] == "+" else 0)]
        candidates = []
        for _, tag in self.model.getBoundary([(3, solid)], oriented=False):
            bounds = self.model.getBoundingBox(2, tag)
            if self._face_kind(face=tag, tolerance=tolerance) == "Plane" and max(abs(bounds[i] - edge) for i in (axis, axis + 3)) <= tolerance:
                candidates.append(tag)
        if len(candidates) != 1:
            raise ValueError("Support face is absent or ambiguous.")
        return candidates[0]

    def clearances(self, *, regions, cutoff):
        """Inspect inter-region distances below cutoff without fragmenting solids.

        All coordinates use model units. Each result includes region names,
        live solid tags, the OCC distance and two closest points. Zero distance
        requires a separate interference check to distinguish contact from overlap.
        """
        if not 0 < cutoff < np.inf:
            raise ValueError("Provide a finite positive clearance cutoff.")
        self.occ.synchronize()
        parts = [(name, tag) for name, group in regions.items() for tag in group]
        tags = {(3, tag) for _, tag in parts}
        if not tags or len(tags) != len(parts) or not tags.issubset(self.model.getEntities(3)):
            raise ValueError("Use distinct live solid tags.")
        bounds = np.array([self.occ.getBoundingBox(3, tag) for _, tag in parts])
        # Sweep the widest coordinate and reject distant boxes before OCC.
        axis = int(np.argmax(np.ptp(bounds[:, :3], axis=0)))
        active = []
        found = []
        for i in np.argsort(bounds[:, axis], kind="stable"):
            active = [j for j in active if bounds[j, axis + 3] + cutoff >= bounds[i, axis]]
            for j in active:
                a, b = sorted((i, j))
                left, first = parts[a]
                right, second = parts[b]
                if left == right:
                    continue
                separation = np.maximum(0, np.maximum(bounds[i, :3] - bounds[j, 3:], bounds[j, :3] - bounds[i, 3:]))
                if np.linalg.norm(separation) >= cutoff:
                    continue
                distance, *coords = self.occ.getDistance(3, first, 3, second)
                if not np.isfinite(distance) or distance < 0:
                    raise ValueError("CAD distance calculation failed.")
                if distance < cutoff:
                    found.append(dict(regions=(left, right), solids=(first, second), distance=distance, points=(tuple(coords[:3]), tuple(coords[3:]))))
            active.append(i)
        return sorted(found, key=lambda row: (row["distance"], row["solids"]))

    def generate(self, *, regions, spacing, sizes=None, curvature=24, optimize=True, order=1, workers=1, gaps=(), gap_intervals=None, minimum_quality=None, size_fields=None, local_gaps=False):
        """Fragment overlapping regions and generate conforming Delaunay tetrahedra.

        Parameters
        ----------
        regions : dict
            Names to lists of solid tags. Later entries win overlaps.
            Include all volumes, including any surrounding matrix.
        spacing : float
            Maximum edge length target in model units.
        sizes : dict, optional
            Region to local size near its surfaces, graded to the bulk
            over three bulk intervals. Distances use model units.
        workers : int
            Upper bound on Gmsh worker threads.
        gaps : iterable of (str, str, int)
            Region pairs and requested intervals across their closest gap.
            Uses CAD distances before fragmentation. This is a size target.
        gap_intervals : int, optional
            Automatically size separated solids in different regions using
            their closest positive distance. Contacts and overlaps are skipped.
        local_gaps : bool
            Refine only where both surfaces of a gap are nearby. The
            default retains whole-region sizing. Targets do not guarantee
            the resulting number of elements across a gap.
        size_fields : callable, optional
            Called once after fragmentation with the CAD session and a
            mapping of final solid tags to region names. Return an iterable
            of live Gmsh mesh field tags. Their minimum is combined with
            region and gap sizes. Leave geometry and physical groups intact.
        minimum_quality : float, optional
            Reject linear tetrahedra below this signed inverse condition
            number after one additional optimization attempt if enabled.
        curvature : int
            Target number of segments per circle.
        optimize : bool
            Apply tetrahedral quality optimization.
        order : {1, 2}
            Quadratic elements follow CAD surfaces including internal
            interfaces. Refine the linear grid if curvature folds an element.

        Returns
        -------
        gmsh.model
            Live labelled model. Export it before closing this context.
        """
        if size_fields is not None and not callable(size_fields):
            raise ValueError("Provide a callable size_fields.")
        if type(order) is not int or order not in (1, 2):
            raise ValueError("Choose element order 1 or 2")
        if type(workers) is not int or workers < 1:
            raise ValueError("Use a positive thread count")
        self.gmsh.option.setNumber("General.NumThreads", workers)
        sizes = dict(sizes or {})
        if not regions or not 0 < spacing < np.inf or type(curvature) is not int or curvature < 4 or sizes.keys() - regions.keys() or any(not 0 < x <= spacing for x in sizes.values()):
            raise ValueError("Check region names and mesh sizes")
        parts = [(name, v) for name, group in regions.items() for v in group]
        tags = [(3, v) for _, v in parts]
        self.occ.synchronize()
        if not tags or len(set(tags)) != len(tags) or set(tags) != set(self.model.getEntities(3)):
            raise ValueError("Assign each solid exactly once")
        if minimum_quality is not None and (order != 1 or not 0 < minimum_quality <= 1):
            raise ValueError("Quality thresholds require linear cells and a value in (0,1].")
        self.detected_gaps = []
        self.minimum_quality = None
        self.minimum_jacobian = None
        if type(local_gaps) is not bool:
            raise ValueError("Choose a Boolean local_gaps option.")
        requests = []
        if gap_intervals is not None:
            if type(gap_intervals) is not int or gap_intervals < 1:
                raise ValueError("Use a positive integer for gap_intervals.")
            for pair in self.clearances(regions=regions, cutoff=spacing * gap_intervals):
                distance = pair["distance"]
                if distance > 0:
                    left, right = pair["regions"]
                    self.detected_gaps.append((left, right, distance))
                    requests.append((left, right, distance, gap_intervals))
        for left, right, count in gaps:
            if left == right or not regions.get(left) or not regions.get(right) or type(count) is not int or count < 1:
                raise ValueError("Choose distinct regions and a positive gap count.")
            distance = min(self.occ.getDistance(3, a, 3, b)[0] for a in regions[left] for b in regions[right])
            if not 0 < distance < np.inf:
                raise ValueError("Gap refinement requires disjoint regions.")
            requests.append((left, right, distance, count))
        local = {}
        for left, right, distance, count in requests:
            target = distance / count
            if target < 1e-7:
                raise ValueError("Gap target below CAD tolerance. Rescale model units.")
            if local_gaps:
                if target < spacing:
                    key = (frozenset((left, right)), distance)
                    local[key] = min(local.get(key, spacing), target)
            else:
                for name in (left, right):
                    sizes[name] = min(sizes.get(name, spacing), target)
        if len(tags) > 1:
            _, maps = self.occ.fragment(tags[:1], tags[1:])
            self.occ.synchronize()
        else:
            maps = [tags]
        owner = {v: name for (name, _), pieces in zip(parts, maps) for d, v in pieces if d == 3}
        field = self.model.mesh.field
        thresholds = []
        distances = {}
        near = set().union(*(pair for pair, _ in local))
        for name in regions:
            solids = [v for v, label in owner.items() if label == name]
            if not solids:
                raise ValueError(f"No remaining volume in {name}")
            self.model.addPhysicalGroup(3, solids, name=name)
            if name in sizes or name in near:
                surfaces = self.model.getBoundary([(3, v) for v in solids], combined=False, oriented=False)
                distance = field.add("Distance")
                field.setNumbers(distance, "SurfacesList", [v for d, v in surfaces])
                distances[name] = distance
            if name in sizes:
                threshold = field.add("Threshold")
                for key, value in dict(InField=distance, SizeMin=sizes[name], SizeMax=spacing, DistMin=sizes[name], DistMax=3 * spacing).items():
                    field.setNumber(threshold, key, value)
                thresholds.append(threshold)
        for (pair, gap), target in local.items():
            # max(d1,d2) confines the fine band to the intersection of
            # the two distance neighborhoods. Reuse final surface fields.
            both = field.add("Max")
            field.setNumbers(both, "FieldsList", sorted(distances[name] for name in pair))
            threshold = field.add("Threshold")
            for key, value in dict(InField=both, SizeMin=target, SizeMax=spacing, DistMin=gap + target, DistMax=gap + 2 * spacing).items():
                field.setNumber(threshold, key, value)
            thresholds.append(threshold)
        if size_fields is not None:
            extra = tuple(size_fields(self, dict(owner)))
            live = set(field.list())
            if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i not in live for i in extra):
                raise ValueError("Return live Gmsh mesh field tags from size_fields.")
            thresholds.extend(extra)
        if thresholds:
            minimum = field.add("Min")
            field.setNumbers(minimum, "FieldsList", thresholds)
            field.setAsBackgroundMesh(minimum)
        for key, value in {"Mesh.MeshSizeMax": spacing, "Mesh.MeshSizeFromCurvature": curvature, "Mesh.MeshSizeExtendFromBoundary": 0, "Mesh.Algorithm3D": 1, "Mesh.Optimize": int(optimize)}.items():
            self.gmsh.option.setNumber(key, value)
        self.model.mesh.generate(3)
        if minimum_quality is not None:
            for attempt in range(2 if optimize else 1):
                if attempt:
                    self.model.mesh.optimize("Netgen")
                elements = self.model.mesh.getElementsByType(4)[0]
                if not len(elements):
                    raise ValueError("No linear tetrahedra were generated.")
                self.minimum_quality = float(np.min(self.model.mesh.getElementQualities(elements, "minSICN")))
                if not np.isfinite(self.minimum_quality):
                    raise ValueError("Nonfinite tetrahedron quality.")
                if self.minimum_quality >= minimum_quality:
                    break
            else:
                raise ValueError(f"Worst tetrahedron quality {self.minimum_quality:.4g} below {minimum_quality:g}. Refine the geometry or inspect small gaps.")
        if order == 2:
            self.model.mesh.setOrder(2)
            if optimize:
                self.model.mesh.optimize("HighOrder")
            elements = self.model.mesh.getElementsByType(11)[0]
            if not len(elements):
                raise ValueError("No complete quadratic tetrahedra were generated.")
            self.minimum_jacobian = float(np.min(self.model.mesh.getElementQualities(elements, "minDetJac")))
            if not np.isfinite(self.minimum_jacobian) or self.minimum_jacobian <= 0:
                raise ValueError("Invalid curved element Jacobian. Reduce spacing or increase curvature resolution.")
        return self.model
