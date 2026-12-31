"""OptiFEM adapter for Scientific-CAD model construction."""

from .core.geometry import CAD as SolidModel
from .meshes import from_gmsh
import numpy as np


class CAD(SolidModel):
    """Build CAD geometry in model units and return native SI spaces."""

    def replay(self, *, features, parameters=None, faces=None):
        """Build a named feature history in a fresh CAD context.

        Parameters
        ----------
        features : sequence of dict
            Each entry has a unique name, an op and its arguments. Supported
            primitives are box (origin, size), cylinder (origin, vector,
            radius), sphere (center, radius), extrude, revolve and sweep
            (points, optional holes and operation arguments), and loft.
            Boolean union, difference and intersection consume two earlier
            names in inputs. Pattern consumes one input, mirror copies one.
            Fillet and chamfer consume one solid and use two signed support
            directions in directions and a scalar size in model units.
            All coordinates are model units and rotations are radians.
        parameters : mapping, optional
            Finite scalar dimensions. Use "$name" in any numeric argument
            to share a dimension between features. No expressions are run.
        faces : mapping, optional
            Boundary names mapped to (final feature name, signed axis).
            A split or absent planar support raises an error.

        Returns
        -------
        tuple
            Live region names mapped to OCC solid tags and boundary names
            mapped to face tags. Tags expire after topology changes. Rebuild
            with the same names in a new context after changing dimensions.
        """
        values = dict(parameters or {})
        if any(not isinstance(key, str) or not key or type(value) not in (int, float) or not np.isfinite(value) for key, value in values.items()):
            raise ValueError("Use finite named dimensions")

        def resolve(value):
            if isinstance(value, (list, tuple)):
                return [resolve(item) for item in value]
            if isinstance(value, str) and value.startswith("$"):
                if value[1:] not in values:
                    raise ValueError(f"Unknown CAD parameter {value}")
                return values[value[1:]]
            if type(value) not in (int, float, bool) or not np.isfinite(value):
                raise ValueError("Use finite CAD dimensions or named parameters")
            return value

        live = {}
        used = set()
        for feature in features:
            args = dict(feature)
            name = args.pop("name", None)
            op = args.pop("op", None)
            inputs = args.pop("inputs", [])
            if not isinstance(name, str) or not name.strip() or name in used:
                raise ValueError("Provide unique feature names")
            used.add(name)
            arity = 2 if op in ("union", "intersection", "difference") else 1 if op in ("mirror", "pattern", "fillet", "chamfer") else 0
            if not isinstance(inputs, (list, tuple)) or len(inputs) != arity or any(not isinstance(key, str) or key not in live for key in inputs) or len(set(inputs)) != arity:
                raise ValueError(f"Invalid or consumed inputs for {name}")
            if op in ("fillet", "chamfer"):
                directions = args.pop("directions", ())
                if len(directions) != 2 or len(live[inputs[0]]) != 1 or set(args) != {"size"}:
                    raise ValueError("Select two support faces on a single part and specify size.")
            args = {key: resolve(value) for key, value in args.items()}
            if op in ("box", "sphere", "cylinder"):
                required = {"box": {"origin", "size"}, "sphere": {"center", "radius"}, "cylinder": {"origin", "vector", "radius"}}[op]
                if set(args) != required or any(np.shape(value) != (() if key == "radius" else (3,)) for key, value in args.items()):
                    raise ValueError(f"Invalid dimensions for {name}")
                if np.any(np.asarray(args.get("size", 1)) <= 0) or args.get("radius", 1) <= 0 or not np.linalg.norm(args.get("vector", [1])):
                    raise ValueError(f"Use positive dimensions and nonzero axes for {name}")
                if op == "box":
                    tag = self.occ.addBox(*args["origin"], *args["size"])
                elif op == "sphere":
                    tag = self.occ.addSphere(*args["center"], args["radius"])
                else:
                    tag = self.occ.addCylinder(*args["origin"], *args["vector"], args["radius"])
                solids = [tag]
            elif op in ("extrude", "revolve", "sweep"):
                surface = self.profile(points=args.pop("points"), holes=args.pop("holes", ()))
                solids = {"extrude": self.extrude, "revolve": self.revolve, "sweep": self.sweep}[op](surface=surface, **args)
            elif op in ("fillet", "chamfer"):
                part = live[inputs[0]]
                supports = [self.face(solid=part[0], direction=d) for d in directions]
                sides = [{tag for _, tag in self.model.getBoundary([(2, face)], oriented=False)} for face in supports]
                edges = sides[0] & sides[1]
                if len(edges) != 1:
                    raise ValueError("Select faces meeting along one edge.")
                solids = self.bevel(solids=part, edges=list(edges), size=args["size"], faces=supports[:1] if op == "chamfer" else None)
            elif op == "loft":
                solids = self.loft(**args)
            elif op in ("pattern", "mirror"):
                solids = (self.pattern if op == "pattern" else self.mirror)(solids=live[inputs[0]], **args)
            elif arity == 2 and not args:
                solids = self.combine(first=live[inputs[0]], second=live[inputs[1]], operation=op)
            else:
                raise ValueError(f"Unsupported CAD operation or arguments for {name}")
            if not solids:
                raise ValueError(f"No solid remains after {name}")
            if op != "mirror":
                for key in inputs:
                    del live[key]
            live[name] = solids
        selected = {}
        for boundary, (name, direction) in (faces or {}).items():
            if len(live.get(name, ())) != 1:
                raise ValueError(f"Boundary {boundary} needs one live solid")
            selected[boundary] = self.face(solid=live[name][0], direction=direction)
        if not live:
            raise ValueError("Provide at least one feature")
        return live, selected

    def assembly_mesh(self, *, parts, boundaries, spacing):
        """Mesh touching components and recover named exterior supports after edits.

        Parameters
        ----------
        parts : dict
            Stable part names mapped to current solid tags, one solid per part.
        boundaries : dict
            Boundary names mapped to (part name, signed direction, face signature).
            Supports must remain fully exposed after axis-aligned scaling.
        spacing : float
            Target spacing in model units.

        Returns
        -------
        tuple
            Conforming linear SI space and exterior facet indices per boundary.
            Positive-volume overlap and partially buried supports are rejected.
        """
        regions = {name: [tag] for name, tag in parts.items()}
        if len(set(parts.values())) != len(parts) or self.interferences(groups=list(regions.values())):
            raise ValueError("Distinct parts must have disjoint interiors.")
        planes = {}
        for name, (part, direction, signature) in boundaries.items():
            solid = parts[part]
            face = self.match_face(solid=solid, signature=signature, resized=True)
            if face != self.face(solid=solid, direction=direction):
                raise ValueError("The boundary no longer matches its support.")
            axis = "xyz".index(direction[1])
            planes[name] = (part, axis, self.occ.getCenterOfMass(2, face)[axis] * self.unit, self.occ.getMass(2, face) * self.unit**2)
        space = self.mesh(regions=regions, spacing=spacing)
        facets = space.boundary_facets
        # Fragmentation splits partially covered supports. Test exposure on
        # exact exterior CAD surfaces, before any polygonal area approximation.
        exterior = {}
        for dimension, tag in self.model.getPhysicalGroups(3):
            volumes = self.model.getEntitiesForPhysicalGroup(dimension, tag)
            faces = self.model.getBoundary([(3, int(volume)) for volume in volumes], oriented=False)
            exterior[self.model.getPhysicalName(dimension, tag)] = [face for _, face in faces if len(self.model.getAdjacencies(2, face)[0]) == 1]
        selected = {}
        for name, (part, axis, level, area) in planes.items():
            exposed = 0.0
            for face in exterior[part]:
                bounds = self.occ.getBoundingBox(2, face)
                if max(abs(bounds[index] - level / self.unit) for index in (axis, axis + 3)) < 1e-6:
                    exposed += self.occ.getMass(2, face) * self.unit**2
            on_plane = np.max(abs(space.points[facets, axis] - level), axis=1) < 1e-6 * self.unit
            elements = space.cells[space.cell_labels == space.region_names.index(part)]
            member = np.zeros(len(space.points), bool)
            member[elements] = True
            ids = np.flatnonzero(on_plane & member[facets].all(1))
            if not len(ids) or not np.isclose(exposed, area, rtol=1e-6, atol=0):
                raise ValueError(f"Check exposure of boundary {name}.")
            selected[name] = ids
        return space, selected

    def mesh(self, *, regions, spacing, sizes=None, curvature=24, optimize=True, order=1, workers=1, gaps=(), gap_intervals=None, minimum_quality=None, local_gaps=False):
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
            Thread budget for Gmsh.
        gaps : sequence
            Region pairs and requested gap intervals, as in generate.
        local_gaps : bool
            Restrict gap refinement to the opposing surface neighborhoods.
        gap_intervals : int, optional
            Automatically size separated solids in different regions using
            their closest positive distance. Contacts and overlaps are skipped.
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
        FunctionSpace
            Independent tetrahedra with region labels, in metres.
        """
        self.generate(regions=regions, spacing=spacing, sizes=sizes, curvature=curvature, optimize=optimize, order=order, workers=workers, gaps=gaps, gap_intervals=gap_intervals, minimum_quality=minimum_quality, local_gaps=local_gaps)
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
