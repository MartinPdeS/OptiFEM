"""Optional OpenCASCADE solids and conforming tetrahedra through Gmsh."""

from pathlib import Path
from threading import Lock
import numpy as np
from .meshes import from_gmsh
from .space import _real

_session = Lock()


class CAD:
    """Own a temporary Gmsh session for constructing and meshing solids.

    Parameters
    ----------
    unit : float
        Metres per model unit. Coordinates and lengths use model units
        throughout the context, including STEP exchange. The default
        represents one micrometre. The returned mesh is in SI metres.
        Use an independent process when another Gmsh session is active.
    """

    def __init__(self, *, unit=1e-6):
        if not 0 < unit < np.inf:
            raise ValueError("Provide a positive model unit")
        self.unit = unit

    def __enter__(self):
        """Start the optional modeller without changing a caller's live model."""
        import gmsh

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
            self.model.add("OptiFEM")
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
        xyz = _real(values=points, name="points")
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

    def import_step(self, *, path, tolerance=None):
        """Import STEP solids, optionally sewing and repairing at a model-unit tolerance."""
        source = Path(path)
        if source.suffix.lower() not in (".step", ".stp") or not source.is_file():
            raise ValueError("Provide a local STEP file")
        parts = self.occ.importShapes(str(source), format="step")
        if tolerance is not None:
            if not 0 < tolerance < np.inf:
                raise ValueError("Use a positive healing tolerance")
            parts = self.occ.healShapes(parts, tolerance=tolerance)
        solids = [v for d, v in parts if d == 3]
        if not solids:
            raise ValueError("No solid volume in STEP file")
        return solids

    def mesh(self, *, regions, spacing, sizes=None, curvature=24, optimize=True, order=1):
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
        curvature : int
            Target number of segments per circle.
        optimize : bool
            Apply tetrahedral quality optimization.
        order : {1, 2}
            Quadratic elements follow CAD surfaces including internal
            interfaces. Refine the linear grid if curvature folds an element.

        Returns
        -------
        FunctionSpace
            Independent tetrahedra with region labels, in metres.
        """
        if type(order) is not int or order not in (1, 2):
            raise ValueError("Choose element order 1 or 2")
        sizes = sizes or {}
        if not regions or not 0 < spacing < np.inf or type(curvature) is not int or curvature < 4 or sizes.keys() - regions.keys() or any(not 0 < x <= spacing for x in sizes.values()):
            raise ValueError("Check region names and mesh sizes")
        parts = [(name, v) for name, group in regions.items() for v in group]
        tags = [(3, v) for _, v in parts]
        self.occ.synchronize()
        if not tags or len(set(tags)) != len(tags) or set(tags) != set(self.model.getEntities(3)):
            raise ValueError("Assign each solid exactly once")
        if len(tags) > 1:
            _, maps = self.occ.fragment(tags[:1], tags[1:])
            self.occ.synchronize()
        else:
            maps = [tags]
        owner = {v: name for (name, _), pieces in zip(parts, maps) for d, v in pieces if d == 3}
        field = self.model.mesh.field
        thresholds = []
        for name in regions:
            solids = [v for v, label in owner.items() if label == name]
            if not solids:
                raise ValueError(f"No remaining volume in {name}")
            self.model.addPhysicalGroup(3, solids, name=name)
            if name in sizes:
                surfaces = self.model.getBoundary([(3, v) for v in solids], combined=False, oriented=False)
                distance = field.add("Distance")
                field.setNumbers(distance, "SurfacesList", [v for d, v in surfaces])
                threshold = field.add("Threshold")
                for key, value in dict(InField=distance, SizeMin=sizes[name], SizeMax=spacing, DistMin=sizes[name], DistMax=3 * spacing).items():
                    field.setNumber(threshold, key, value)
                thresholds.append(threshold)
        if thresholds:
            minimum = field.add("Min")
            field.setNumbers(minimum, "FieldsList", thresholds)
            field.setAsBackgroundMesh(minimum)
        for key, value in {"Mesh.MeshSizeMax": spacing, "Mesh.MeshSizeFromCurvature": curvature, "Mesh.MeshSizeExtendFromBoundary": 0, "Mesh.Algorithm3D": 1, "Mesh.Optimize": int(optimize)}.items():
            self.gmsh.option.setNumber(key, value)
        self.model.mesh.generate(3)
        if order == 2:
            self.model.mesh.setOrder(2)
            if optimize:
                self.model.mesh.optimize("HighOrder")
        return from_gmsh(model=self.model, scale=self.unit)

    def ring_mesh(self, *, ring, spacing, gap_intervals=3, margin=None, order=1):
        """Fit a Microring and bus in a dielectric box using SI input lengths.

        Parameters
        ----------
        ring : Microring
            Ring and bus with the same rectangular cross section.
        spacing, margin : float
            Bulk size and cladding clearance in metres.
        gap_intervals : int
            Target number of edges across the coupling gap.
        order : {1, 2}
            Spatial order for the thermal or electrostatic field.

        Returns
        -------
        FunctionSpace
            Three labelled regions named host, ring and bus.
        """
        if type(gap_intervals) is not int or gap_intervals < 1:
            raise ValueError("Use a positive gap subdivision count")
        radius, width, height, gap = [v / self.unit for v in (ring.radius, ring.width, ring.height, ring.gap)]
        clearance = (margin if margin is not None else ring.width) / self.unit
        if not 0 < clearance < np.inf or not 0 < spacing < np.inf:
            raise ValueError("Check clearance and spacing")
        inside = radius - width / 2
        outside = radius + width / 2
        extent = outside + clearance
        profile = self.profile(points=[(inside, 0, 0), (outside, 0, 0), (outside, 0, height), (inside, 0, height)])
        annulus = self.revolve(surface=profile)
        bus = self.occ.addBox(-extent, outside + gap, 0, 2 * extent, width, height)
        host = self.occ.addBox(-extent, -extent, -clearance, 2 * extent, 2 * extent + gap + width, height + 2 * clearance)
        size = min(spacing / self.unit, width / 2, height, gap / gap_intervals)
        return self.mesh(order=order, regions={"host": [host], "ring": annulus, "bus": [bus]}, spacing=spacing / self.unit, sizes={"ring": size, "bus": size}, curvature=max(24, int(np.ceil(2 * np.pi * np.sqrt(radius / gap)))))
