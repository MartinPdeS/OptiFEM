"""Conservative, opt-in OpenCASCADE shell sewing and cylindrical bore removal."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import dist, isclose, isfinite, pi
from numbers import Real
from pathlib import Path

import numpy as np

from .cad import CAD
from .cad_import import _match, _snapshot


@dataclass(frozen=True)
class RepairResult:
    """Live CAD plus SI evidence. Only the final tags are valid for meshing."""

    cad: CAD
    tags: tuple[int, ...]
    before: tuple[dict, ...]
    after: tuple[dict, ...]
    source_faces: tuple[dict, ...]
    sewn: tuple[dict, ...]
    issues: tuple[dict, ...]
    filled_bores: tuple[dict, ...]
    residual: tuple[dict, ...]
    collapsed_edges: tuple[int, ...] = ()


def _faces(cad):
    model, occ, unit = cad.model, cad.occ, cad.unit
    result = []
    for _, tag in model.getEntities(2):
        edges = []
        for _, edge in model.getBoundary([(2, tag)], combined=False, oriented=False):
            length = float(occ.getMass(1, edge) * unit)
            center = tuple(float(x * unit) for x in occ.getCenterOfMass(1, edge))
            edges.append(dict(tag=edge, kind=model.getType(1, edge), length_m=length, center_m=center))
        area = float(occ.getMass(2, tag) * unit**2)
        center = tuple(float(x * unit) for x in occ.getCenterOfMass(2, tag))
        bounds = tuple(float(x * unit) for x in occ.getBoundingBox(2, tag))
        if not isfinite(area) or area <= 0 or not edges:
            raise ValueError(f"Invalid surface {tag}. Check its area and trim curves.")
        result.append(dict(tag=tag, kind=model.getType(2, tag), area_m2=area, center_m=center, bounds_m=bounds, edges=tuple(edges)))
    return tuple(result)


def _diagnose(faces, size):
    seen = set()
    for face in faces:
        perimeter = 0.0
        for edge in face["edges"]:
            length = edge["length_m"]
            perimeter += length
            if edge["tag"] not in seen and 0 < length <= size:
                yield dict(issue="short_edge", **edge)
                seen.add(edge["tag"])
        if perimeter > 0:
            width = 2 * face["area_m2"] / perimeter
            compactness = 2 * pi * width / perimeter
            if width <= size and compactness < 0.1:
                yield dict(issue="sliver_face", tag=face["tag"], width_m=width, compactness=compactness)


def _check_trims(source, final, tolerance):
    """Match face-by-face, including repeated seam occurrences and split trims."""
    if len(source) != len(final):
        raise ValueError("Surface count changed unexpectedly.")
    remaining = list(final)
    for face in source:
        matches = [f for f in remaining if f["kind"] == face["kind"] and isclose(f["area_m2"], face["area_m2"], rel_tol=1e-8) and dist(f["center_m"], face["center_m"]) <= tolerance and max(abs(x - y) for x, y in zip(f["bounds_m"], face["bounds_m"], strict=True)) <= tolerance]
        if len(matches) != 1:
            raise ValueError(f"Surface {face['tag']} changed or has ambiguous matches.")
        other = matches[0]
        remaining.remove(other)
        edges = list(other["edges"])
        for edge in face["edges"]:
            for index, item in enumerate(edges):
                if item["kind"] == edge["kind"] and isclose(item["length_m"], edge["length_m"], rel_tol=1e-8) and dist(item["center_m"], edge["center_m"]) <= tolerance:
                    edges.pop(index)
                    break
            else:
                raise ValueError(f"Changed trim edge {edge['tag']} on face {face['tag']}.")
        if edges:
            raise ValueError(f"Additional trim edges on face {face['tag']}.")


def _sew(cad, faces, before, tolerance):
    model = cad.model
    for dim in (2, 1):
        owned = model.getBoundary(model.getEntities(dim), combined=False, oriented=False)
        if set(model.getEntities(dim - 1)).difference(owned):
            raise ValueError("Remove unattached edges and vertices before sewing.")
    shortest = min(edge["length_m"] for face in faces for edge in face["edges"])
    if tolerance > shortest * 1e-3:
        raise ValueError("Limit sewing tolerance to 0.1% of the shortest edge. Do not sew degenerate poles.")
    cad.occ.healShapes([], tolerance=tolerance / cad.unit, fixDegenerated=False, fixSmallEdges=False, fixSmallFaces=False, sewFaces=True, makeSolids=True)
    sewn = _snapshot(cad)
    # Independent acceptance gate even when the joining radius is larger.
    tolerance = min(tolerance, shortest * 1e-6)
    if before:
        _match(before, sewn, tolerance, 1e-8)
    elif len(sewn) != 1:
        raise ValueError("Sew a single shell at a time to preserve part identities.")
    _check_trims(faces, _faces(cad), tolerance)
    return sewn


def _collapse(cad, faces, before, tolerance, budget):
    if len(before) != 1:
        raise ValueError("Short-edge repair requires one closed solid.")
    original = before[0]
    edges = {e["tag"]: e for face in faces for e in face["edges"]}
    # OCC represents a spherical pole by an Unknown edge with roundoff
    # length. Keep it in the expected trims, including multiplicity,
    # type, center and length checks. Never request its disappearance.
    poles = {e["tag"] for f in faces if f["kind"] == "Sphere" for e in f["edges"] if e["kind"] == "Unknown" and 0 <= e["length_m"] <= tolerance * 1e-8}
    tiny = {t for t, e in edges.items() if t not in poles and 0 < e["length_m"] <= tolerance}
    if not tiny:
        return before, ()
    retained = [e["length_m"] for t, e in edges.items() if t not in tiny and t not in poles]
    if not retained or min(retained) < 1000 * tolerance:
        raise ValueError("Other edges or degenerate poles lie too close to the collapse tolerance.")
    # No face may vanish, and every remaining trim occurrence must match.
    expected = [dict(f, edges=tuple(e for e in f["edges"] if e["tag"] not in tiny)) for f in faces]
    if any(not f["edges"] for f in expected):
        raise ValueError("Short-edge repair could erase a face.")
    occ, model = cad.occ, cad.model
    occ.healShapes([], tolerance=tolerance / cad.unit, fixDegenerated=False, fixSmallEdges=True, fixSmallFaces=False, sewFaces=True, makeSolids=True)
    occ.synchronize()
    if not model.getEntities(3):
        # OCC can leave a closed shell after collapsing a trim. Reconstruct
        # only from the complete set of preserved faces in this disposable model.
        present = model.getEntities(2)
        if len(present) != len(faces):
            raise ValueError("Collapse changed the face count.")
        loop = occ.addSurfaceLoop([t for _, t in present], sewing=True)
        occ.addVolume([loop])
        occ.synchronize()
        for d in (3, 2, 1):
            used = model.getBoundary(model.getEntities(d), combined=False, oriented=False)
            remnants = set(model.getEntities(d - 1)).difference(used)
            if remnants:
                occ.remove(sorted(remnants), recursive=True)
                occ.synchronize()
    after = _snapshot(cad)
    if len(after) != 1:
        raise ValueError("Collapse changed the solid count.")
    final = after[0]
    if abs(final["volume_m3"] / original["volume_m3"] - 1) > min(budget, 1e-8) or dist(final["center_m"], original["center_m"]) > tolerance or any(abs(a - b) > tolerance for a, b in zip(final["bounds_m"], original["bounds_m"], strict=True)):
        raise ValueError("Collapse changed solid volume, center or bounds.")
    _check_trims(expected, _faces(cad), tolerance)
    return after, tuple(sorted(tiny))


def _bore(cad, solid, face, faces, size):
    """Recognize only a complete cylindrical wall meeting two planar annuli."""
    if face["kind"] != "Cylinder" or len(face["edges"]) != 4:
        return None
    circles = [e for e in face["edges"] if e["kind"] == "Circle"]
    lines = [e for e in face["edges"] if e["kind"] == "Line"]
    if len(circles) != 2 or len(lines) != 2 or lines[0]["tag"] != lines[1]["tag"]:
        return None
    radius = circles[0]["length_m"] / (2 * pi)
    if not 0 < 2 * radius <= size or not isclose(circles[0]["length_m"], circles[1]["length_m"], rel_tol=1e-9):
        return None
    a, b = (np.array(e["center_m"]) for e in circles)
    depth = dist(a, b)
    if not isclose(depth, lines[0]["length_m"], rel_tol=1e-9) or not isclose(face["area_m2"], 2 * pi * radius * depth, rel_tol=1e-9):
        return None
    supports = []
    for circle in circles:
        adjacent = [f for f in faces if f["kind"] == "Plane" and any(e["tag"] == circle["tag"] for e in f["edges"])]
        if len(adjacent) != 1 or len(adjacent[0]["edges"]) <= 1:
            return None
        # A concentric second rim indicates a stepped hole or raised boss.
        # The wall alone cannot describe the whole feature in that case.
        if any(e["kind"] == "Circle" and e["tag"] != circle["tag"] and dist(e["center_m"], circle["center_m"]) <= 1e-8 * radius for e in adjacent[0]["edges"]):
            return None
        supports.append(adjacent[0]["tag"])
    if supports[0] == supports[1]:
        return None
    # Distinguish an empty bore from a small cylindrical connecting post.
    center = (a + b) / 2
    offset = (b - a) * min(0.01, radius / depth)
    probes = np.array([a - offset, center, b + offset]) / cad.unit
    if cad.model.isInside(3, solid, probes.ravel()):
        return None
    return dict(face=face["tag"], supports=tuple(supports), radius_m=radius, depth_m=depth, volume_m3=pi * radius**2 * depth, center_m=tuple(map(float, center)), rims=tuple(circles))


def _add_mass(record, key, mass, center):
    original = record[key]
    record[key] += mass
    record["center_m"] = tuple((x * original + y * mass) / record[key] for x, y in zip(record["center_m"], center, strict=True))


def _fill(cad, part, faces, holes, budget):
    volume = sum(h["volume_m3"] for h in holes)
    if volume > budget * part["volume_m3"]:
        raise ValueError(f"Filling would add {volume:.9g} m³, exceeding the permitted volume fraction.")
    expected = dict(part)
    walls = [h["face"] for h in holes]
    kept = {f["tag"]: dict(f) for f in faces if f["tag"] not in walls}
    for hole in holes:
        _add_mass(expected, "volume_m3", hole["volume_m3"], hole["center_m"])
        for tag, rim in zip(hole["supports"], hole["rims"], strict=True):
            support = kept[tag]
            _add_mass(support, "area_m2", pi * hole["radius_m"] ** 2, rim["center_m"])
            support["edges"] = tuple(edge for edge in support["edges"] if edge["tag"] != rim["tag"])
    expected["faces"] = tuple(dict(f, edge_count=len(f["edges"])) for f in kept.values())
    lengths = {e["tag"]: e["length_m"] for f in kept.values() for e in f["edges"] if e["tag"] not in part["pole_edges"]}
    expected["edge_lengths_m"] = tuple(sorted(lengths.values()))
    if not hasattr(cad.occ, "defeature"):
        raise ValueError("Install a Gmsh build with OCC defeature support.")
    cad.occ.defeature([part["tag"]], walls, removeVolume=True)
    after = _snapshot(cad)
    tolerance = dist(part["bounds_m"][:3], part["bounds_m"][3:]) * 1e-9
    _match((expected,), after, tolerance, 1e-9)
    _check_trims(tuple(kept.values()), _faces(cad), tolerance)
    # Check that all requested passages actually became material, in addition
    # to checking the aggregate moments and surviving boundary topology.
    for hole in holes:
        left, right = (np.array(rim["center_m"]) / cad.unit for rim in hole["rims"])
        probes = np.linspace(left, right, 7)[1:-1]
        if cad.model.isInside(3, after[0]["tag"], probes.ravel()) != len(probes):
            raise ValueError(f"Unfilled passage at former face {hole['face']}.")
    actual = after[0]["volume_m3"] - part["volume_m3"]
    if not isclose(actual, volume, rel_tol=1e-6) or actual > budget * part["volume_m3"]:
        raise ValueError("Added volume does not match the authorized bores.")
    return after


@contextmanager
def repair_cad(*, path, feature_size, unit=1e-3, sew_tolerance=None, fill_bores=False, max_volume_fraction=1e-4, collapse_tolerance=None):
    """Diagnose a local STEP or BREP file in a temporary CAD session.

    Lengths are SI. Set sew_tolerance to enable sewing. Set fill_bores=True
    to authorize filling all recognized through-bores of diameter at most
    feature_size in a single solid, subject to the cumulative volume limit.
    Review the dry run first. The original file is never written.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in (".step", ".stp", ".brep") or not source.is_file() or source.stat().st_size == 0:
        raise ValueError("Provide a nonempty STEP or BREP file.")
    controls = (unit, feature_size, max_volume_fraction) + (() if sew_tolerance is None else (sew_tolerance,))
    if type(fill_bores) is not bool or any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) or v <= 0 for v in controls) or max_volume_fraction > 0.01:
        raise ValueError("Use positive finite lengths, a Boolean fill_bores and a volume fraction up to 0.01.")
    if suffix != ".brep" and unit != 1e-3:
        raise ValueError("STEP requires unit=1e-3.")
    if collapse_tolerance is not None:
        if isinstance(collapse_tolerance, bool) or not isinstance(collapse_tolerance, Real) or not 0 < collapse_tolerance <= feature_size:
            raise ValueError("Use a positive collapse tolerance no larger than feature_size.")
        if fill_bores or sew_tolerance is not None:
            raise ValueError("Run short-edge collapse separately from sewing and bore filling.")
    with CAD(unit=float(unit)) as cad:
        try:
            if suffix != ".brep":
                cad.gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            cad.occ.importShapes(str(source), highestDimOnly=False, format="brep" if suffix == ".brep" else "step")
            cad.occ.synchronize()
            original = _faces(cad)
            if not original:
                raise ValueError("No surfaces to repair.")
            before = _snapshot(cad) if cad.model.getEntities(3) or sew_tolerance is None else ()
            sewn = _sew(cad, original, before, sew_tolerance) if sew_tolerance is not None else ()
            after = sewn or before
            collapsed = ()
            if collapse_tolerance is not None:
                after, collapsed = _collapse(cad, original, before, collapse_tolerance, max_volume_fraction)
            faces = _faces(cad) if sewn or collapsed else original
            issues = tuple(_diagnose(original, feature_size))
            if fill_bores and len(after) != 1:
                raise ValueError("Defeaturing requires one solid. Separate assemblies to protect interfaces.")
            holes = ()
            if len(after) == 1:
                holes = tuple(hole for face in faces if (hole := _bore(cad, after[0]["tag"], face, faces, feature_size)))
            candidates = tuple(dict(issue="small_bore", **h) for h in holes)
            if fill_bores and holes:
                after = _fill(cad, after[0], faces, holes, max_volume_fraction)
            final_faces = _faces(cad) if fill_bores and holes else faces
            residual = tuple(_diagnose(final_faces, feature_size)) + (() if fill_bores else candidates)
        except Exception as error:
            raise ValueError(f"CAD repair rejected: {error}") from error
        yield RepairResult(cad, tuple(p["tag"] for p in after), before, after, original, sewn, issues + candidates, holes if fill_bores else (), residual, collapsed)
