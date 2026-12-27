"""Rebind named solid and exterior face selections after CAD exchange."""

from math import dist, isclose, isfinite
from numbers import Integral, Real

import numpy as np

from .cad_import import _snapshot
from .cad_verification import checked_cad_mesh


def _name(value):
    return isinstance(value, str) and value.strip() and "\0" not in value


def _tag(value):
    return isinstance(value, Integral) and not isinstance(value, bool) and value > 0


def capture_selections(*, imported, parts, faces):
    """Return a JSON-compatible geometric description without transient tags.

    Assign each solid in a checked import a unique part name. Map exterior
    selection names to (part name, live face tag) pairs. Select each face
    once. The result uses world coordinates in metres.
    """
    if not isinstance(parts, dict) or not isinstance(faces, dict) or any(not _name(k) or k == "background" or not _tag(v) for k, v in parts.items()):
        raise ValueError("Provide one named solid tag per part and named faces.")
    solids = {part["tag"]: part for part in imported.after}
    if set(parts.values()) != solids.keys() or len(parts) != len(solids):
        raise ValueError("Assign each imported solid exactly once.")
    records = {}
    lookup = {}
    for name, tag in parts.items():
        solid = solids[tag]
        surfaces = []
        for face in solid["faces"]:
            record = dict(kind=face["kind"], area_m2=face["area_m2"], center_m=list(face["center_m"]), bounds_m=list(face["bounds_m"]), edge_count=face["edge_count"], selection=None)
            lookup[name, face["tag"]] = record
            surfaces.append(record)
        records[name] = dict(volume_m3=solid["volume_m3"], center_m=list(solid["center_m"]), bounds_m=list(solid["bounds_m"]), faces=surfaces)
    for name, pair in faces.items():
        if not _name(name) or not isinstance(pair, (list, tuple)) or len(pair) != 2 or not _name(pair[0]) or not _tag(pair[1]):
            raise ValueError("Map each selection name to a part name and face tag.")
        record = lookup.get(tuple(pair))
        if record is None or record["selection"] is not None:
            raise ValueError(f"Unknown or repeated face for {name}. Verify the owning part.")
        record["selection"] = name
    return dict(version=1, parts=records)


def _validate(saved):
    def number(x):
        return type(x) in (float, int) and isfinite(x)

    def geometry(record, quantity, keys):
        if not isinstance(record, dict) or record.keys() != {"center_m", "bounds_m", quantity, *keys} or not number(record[quantity]) or record[quantity] <= 0:
            raise ValueError(f"Invalid saved CAD {quantity} or unsupported selection schema.")
        for key, width in (("center_m", 3), ("bounds_m", 6)):
            values = record[key]
            if not isinstance(values, list) or len(values) != width or not all(map(number, values)):
                raise ValueError(f"Expected {width} finite coordinates in {key}.")
        box = record["bounds_m"]
        if any(a > b for a, b in zip(box[:3], box[3:])):
            raise ValueError("Reversed CAD bounds.")

    if not isinstance(saved, dict) or saved.keys() != {"version", "parts"} or type(saved["version"]) is not int or saved["version"] != 1 or not isinstance(saved["parts"], dict) or not saved["parts"]:
        raise ValueError("Expected a version 1 CAD selection record.")
    names = set()
    for name, part in saved["parts"].items():
        geometry(part, "volume_m3", {"faces"})
        if not _name(name) or name == "background" or not isinstance(part["faces"], list) or not part["faces"]:
            raise ValueError("Invalid saved part name or face list.")
        for face in part["faces"]:
            geometry(face, "area_m2", {"kind", "selection", "edge_count"})
            if not _name(face["kind"]) or type(face["edge_count"]) is not int or face["edge_count"] < 0:
                raise ValueError("Invalid face type or edge count.")
            selection = face["selection"]
            if selection is not None:
                if not _name(selection) or selection in names:
                    raise ValueError("Expected unique face selection names.")
                names.add(selection)


def _unique(saved, candidates, name, tolerance, rtol):
    face = "area_m2" in saved
    quantity = "area_m2" if face else "volume_m3"
    matches = []
    for candidate in candidates:
        if face and (saved["kind"], saved["edge_count"]) != (candidate["kind"], candidate["edge_count"]):
            continue
        if not isclose(saved[quantity], candidate[quantity], rel_tol=rtol):
            continue
        if dist(saved["center_m"], candidate["center_m"]) > tolerance:
            continue
        if all(abs(x - y) <= tolerance for x, y in zip(saved["bounds_m"], candidate["bounds_m"])):
            matches.append(candidate)
    if len(matches) != 1:
        raise ValueError(f"{name} is absent or ambiguous ({len(matches)} matches). Review the geometry and select again.")
    return matches[0]


def _boundaries(cad, space, selected, tolerance, rtol):
    """Recover surface triangles by connectivity, including curved supports."""
    model = cad.model
    solids = {}
    for dim, group in model.getPhysicalGroups(3):
        (solid,) = model.getEntitiesForPhysicalGroup(dim, group)
        solids[model.getPhysicalName(dim, group)] = int(solid)

    # TetrahedralMesh.from_gmsh compacts the used volume node tags in
    # ascending order. Verify this correspondence before using it.
    used = np.unique(model.mesh.getElementsByType(4)[1])
    ids, xyz, _ = model.mesh.getNodes()
    perm = np.argsort(ids)
    rows = perm[np.searchsorted(ids[perm], used)]
    if not np.array_equal(ids[rows], used) or not np.array_equal(np.asarray(xyz).reshape(-1, 3)[rows] * cad.unit, space.points):
        raise ValueError("The CAD and solver node maps differ. Regenerate selections.")
    exterior = {tuple(sorted(used[nodes])): i for i, nodes in enumerate(space.boundary_facets)}
    result = {}
    assigned = set()
    candidates = {}
    for part in dict.fromkeys(part for part, _ in selected.values()):
        # Fragmentation can replace tags, split a face or bury it. Resolve
        # only within the named physical volume after fragmentation.
        candidates[part] = []
        for _, tag in model.getBoundary([(3, solids[part])], oriented=False):
            candidates[part].append(
                dict(
                    tag=tag,
                    kind=model.getType(2, tag),
                    edge_count=len(model.getBoundary([(2, tag)], combined=False, oriented=False)),
                    area_m2=cad.occ.getMass(2, tag) * cad.unit**2,
                    center_m=np.asarray(cad.occ.getCenterOfMass(2, tag)) * cad.unit,
                    bounds_m=np.asarray(cad.occ.getBoundingBox(2, tag)) * cad.unit,
                )
            )
    for name, (part, saved) in selected.items():
        face = _unique(saved, candidates[part], name, tolerance, rtol)["tag"]
        if list(model.getAdjacencies(2, face)[0]) != [solids[part]]:
            raise ValueError(f"{name} is no longer an exterior face of {part}.")
        triangles = np.asarray(model.mesh.getElementsByType(2, face)[1]).reshape(-1, 3)
        indices = np.array([exterior.get(tuple(sorted(nodes)), -1) for nodes in triangles], dtype=np.intp)
        if not len(indices) or np.any(indices < 0) or len(np.unique(indices)) != len(indices) or assigned.intersection(indices):
            raise ValueError(f"Missing, repeated or shared solver facets for {name}.")
        assigned.update(indices)
        indices.sort()
        indices.flags.writeable = False
        result[name] = indices
    return result


def mesh_selections(*, imported, selections, spacing, tolerance=1e-12, rtol=1e-8, **options):
    """Mesh a checked reimport and return (CheckedAssembly, exterior facet IDs).

    Match SI positions within tolerance in metres and areas and volumes
    within rtol. Use model units for spacing and sizes, as in checked_cad_mesh.
    Declare expected bonds with contacts. Require a fresh checked_import.
    """
    _validate(selections)
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in (tolerance, rtol)) or tolerance < 0 or not 0 <= rtol < 1:
        raise ValueError("Use finite nonnegative tolerance in metres and 0 <= rtol < 1.")
    cad = imported.cad
    current = _snapshot(cad)
    if len(current) != len(selections["parts"]):
        raise ValueError("The solid count changed. Review all part assignments.")
    regions, selected = {}, {}
    for name, saved in selections["parts"].items():
        solid = _unique(saved, current, name, tolerance, rtol)
        regions[name] = [solid["tag"]]
        if len(saved["faces"]) != len(solid["faces"]):
            raise ValueError(f"Face count changed for {name}. Review its boundaries.")
        seen = set()
        for face in saved["faces"]:
            label = face["selection"]
            match = _unique(face, solid["faces"], label or f"Face on {name}", tolerance, rtol)
            if match["tag"] in seen:
                raise ValueError(f"Multiple saved faces map to one face on {name}.")
            seen.add(match["tag"])
            if label is not None:
                selected[label] = name, face
    if len({tags[0] for tags in regions.values()}) != len(current):
        raise ValueError("Multiple part assignments resolve to one solid.")
    assembly = checked_cad_mesh(cad=cad, regions=regions, spacing=spacing, **options)
    return assembly, _boundaries(cad, assembly.space, selected, tolerance, rtol) if selected else {}
