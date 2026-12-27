"""Checked STEP and OpenCASCADE BREP imports in an isolated CAD session."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from math import dist, isclose, isfinite
from numbers import Real
from pathlib import Path

import numpy as np

from .cad import CAD


@dataclass(frozen=True)
class CheckedImport:
    """Live CAD model and SI snapshots before and after optional sewing."""

    cad: CAD
    tags: tuple[int, ...]
    before: tuple[dict, ...]
    after: tuple[dict, ...]
    heal_tolerance: float | None


def _collapsed_edge(model, edge, face, vertex, tolerance):
    kind = model.getType(2, face)
    if kind in ("Sphere", "Cone"):
        return True
    if kind != "BSpline surface":
        return False
    # Follow the edge's own parameter curve. A singularity elsewhere
    # on the surface does not justify ignoring a loose or open trim.
    t = np.linspace(*model.getParametrizationBounds(1, edge), 33).ravel()
    uv = np.asarray(model.reparametrizeOnSurface(1, edge, t, face)).reshape(-1, 2)
    if len(uv) != len(t) or not np.isfinite(uv).all() or not np.any(np.ptp(uv, axis=0) > 0):
        return False
    points = np.asarray(model.getValue(2, face, uv.ravel())).reshape(-1, 3)
    pole = model.getValue(0, vertex, [])
    return len(points) == len(t) and np.all(np.linalg.norm(points - pole, axis=1) <= tolerance)


def _snapshot(cad):
    model, occ, unit = cad.model, cad.occ, cad.unit
    occ.synchronize()
    solids = model.getEntities(3)
    if not solids:
        raise ValueError("No solid volume. Check for open shells or a damaged exchange file.")
    # Import all dimensions. A valid solid alone must not mask loose sheets,
    # construction curves or unattached vertices in the same file.
    for dim in (3, 2, 1):
        entities = model.getEntities(dim)
        owned = model.getBoundary(entities, combined=False, oriented=False) if entities else []
        extra = set(model.getEntities(dim - 1)).difference(owned)
        if extra:
            raise ValueError(f"Unattached geometry at dimension {dim - 1}, tag {min(extra)[1]}. Export closed solids only.")
        if dim == 3 and any(count > 2 for count in Counter(owned).values()):
            raise ValueError("Non-manifold face shared by more than two solids.")

    def geometry(dim, tag):
        mass = float(occ.getMass(dim, tag) * unit**dim)
        center = tuple(float(x * unit) for x in occ.getCenterOfMass(dim, tag))
        bounds = tuple(float(x * unit) for x in occ.getBoundingBox(dim, tag))
        if mass <= 0 or not all(map(isfinite, (mass, *center, *bounds))):
            raise ValueError(f"Invalid measure or coordinates at dimension {dim}, tag {tag}.")
        return mass, center, bounds

    records = []
    for _, tag in solids:
        volume, center, bounds = geometry(3, tag)
        size = dist(bounds[:3], bounds[3:])
        faces = []
        counts = Counter()
        for _, face in model.getBoundary([(3, tag)], combined=False, oriented=False):
            area, centroid, box = geometry(2, face)
            if model.getType(2, face) == "Torus":
                # Both toroidal parameters are periodic in radians. A trim
                # extending beyond one period can hide a folded seam even
                # when all topological edges have the expected incidence.
                low, high = model.getParametrizationBounds(2, face)
                span = np.subtract(high, low)
                if not np.all((span > 0) & (span <= 2 * np.pi + 1e-7)):
                    raise ValueError(f"Ambiguous toroidal trim on face {face}. Check periodic seams or split the face.")
            edges = model.getBoundary([(2, face)], combined=False, oriented=False)
            counts.update(edge for _, edge in edges)
            faces.append(dict(tag=face, kind=model.getType(2, face), area_m2=area, center_m=centroid, bounds_m=box, edge_count=len(edges)))
        if not faces:
            raise ValueError(f"Solid {tag} has no boundary faces.")
        lengths, poles = [], []
        for edge, count in counts.items():
            length = float(occ.getMass(1, edge) * unit)
            # Rounded STEP coordinates can leave a residual arc length at a pole.
            # Require a single face and a collapsed parameter edge.
            if count == 1 and model.getType(1, edge) == "Unknown" and 0 <= length <= 256 * np.finfo(float).eps * size:
                neighbors, ends = model.getAdjacencies(1, edge)
                if len(ends) == 2 and ends[0] == ends[1] and len(neighbors) == 1 and _collapsed_edge(model, edge, int(neighbors[0]), int(ends[0]), 256 * np.finfo(float).eps * size / unit):
                    poles.append(edge)
                    continue
            if count != 2 or not isfinite(length) or length <= 0:
                raise ValueError(f"Solid {tag} has open, non-manifold or degenerate edge {edge} (incidence {count}).")
            lengths.append(length)
        records.append(dict(tag=tag, name=model.getEntityName(3, tag).strip(), volume_m3=volume, center_m=center, bounds_m=bounds, faces=tuple(faces), edge_lengths_m=tuple(sorted(lengths)), pole_edges=tuple(poles)))

    overlaps = cad.interferences(groups=[[tag] for _, tag in solids])
    if overlaps:
        i, j, volume = overlaps[0]
        raise ValueError(f"Solids {solids[i][1]} and {solids[j][1]} overlap by {volume * unit**3:.8g} m³. Resolve the material assignment before meshing.")
    return tuple(records)


def _match(before, after, tolerance, rtol):
    # OCC tags are session-local and can be reassigned. Require a unique
    # geometric match for every part and every face before reusing a model.
    def unique(original, candidates, key, identity):
        matches = [item for item in candidates if item[identity] == original[identity] and isclose(item[key], original[key], rel_tol=rtol) and dist(item["center_m"], original["center_m"]) <= tolerance and max(abs(a - b) for a, b in zip(item["bounds_m"], original["bounds_m"])) <= tolerance]
        if len(matches) != 1:
            raise ValueError(f"Healing changed or ambiguously matched {key} for tag {original['tag']}. Retry without healing.")
        return matches[0]

    if len(before) != len(after):
        raise ValueError("Healing changed the solid count.")
    matched = []
    for original in before:
        part = unique(original, after, "volume_m3", "name")
        matched.append(part["tag"])
        left, right = original["edge_lengths_m"], part["edge_lengths_m"]
        if len(left) != len(right) or len(original["pole_edges"]) != len(part["pole_edges"]) or any(not isclose(a, b, rel_tol=rtol) for a, b in zip(left, right)):
            raise ValueError(f"Healing altered edges of solid {original['tag']}.")
        faces = part["faces"]
        if len(original["faces"]) != len(faces):
            raise ValueError(f"Healing changed the face count of solid {original['tag']}.")
        ids = set()
        for face in original["faces"]:
            candidate = unique(face, faces, "area_m2", "kind")
            if candidate["edge_count"] != face["edge_count"] or candidate["tag"] in ids:
                raise ValueError(f"Healing altered the boundary of face {face['tag']}.")
            ids.add(candidate["tag"])
    if len(set(matched)) != len(after):
        raise ValueError("Healing merged part identities.")


@contextmanager
def checked_import(*, path, unit=1e-3, heal_tolerance=None, rtol=1e-8):
    """Yield checked solids in a disposable Gmsh session.

    STEP coordinates are converted to millimetres. For unitless BREP,
    supply metres per model unit. Set heal_tolerance in metres to opt in
    to OCC sewing. rtol applies to relative length, area and volume changes.
    The original file is never rewritten. Tags expire after topology edits.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in (".step", ".stp", ".brep") or not source.is_file() or source.stat().st_size == 0:
        raise ValueError("Provide a nonempty local STEP, STP or BREP file.")
    kind = "brep" if suffix == ".brep" else "step"
    controls = (unit, rtol) if heal_tolerance is None else (unit, rtol, heal_tolerance)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v <= 0 for v in controls) or rtol >= 1:
        raise ValueError("Expected finite positive unit and healing tolerance, with 0 < rtol < 1.")
    if kind == "step" and unit != 1e-3:
        raise ValueError("STEP import converts lengths to millimetres. Use unit=1e-3.")
    with CAD(unit=float(unit)) as cad:
        try:
            if kind == "step":
                cad.gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            cad.occ.importShapes(str(source), highestDimOnly=False, format=kind)
            before = after = _snapshot(cad)
            if heal_tolerance is not None:
                if any(heal_tolerance >= length for part in before for length in part["edge_lengths_m"]):
                    raise ValueError("Healing tolerance reaches an existing edge length. Reduce it to preserve small features.")
                cad.occ.healShapes([], tolerance=float(heal_tolerance / unit), fixDegenerated=False, fixSmallEdges=False, fixSmallFaces=False, sewFaces=True, makeSolids=True)
                after = _snapshot(cad)
                _match(before, after, heal_tolerance, rtol)
        except Exception as error:
            # Gmsh Python raises a plain Exception for OpenCASCADE failures.
            detail = str(error).strip() or "OpenCASCADE failed to read or synchronize the shape. Re-export closed solids as STEP and check the source geometry."
            raise ValueError(f"Rejected {kind.upper()} geometry: {detail}") from error
        yield CheckedImport(cad, tuple(p["tag"] for p in after), before, after, heal_tolerance)
