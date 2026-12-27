"""Classify OCC assembly interfaces before committing to a Boolean tolerance."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import combinations
from math import isfinite
from numbers import Real


@dataclass(frozen=True)
class Contact:
    """Pair classification with SI distance, area and intersection volume."""

    parts: tuple[str, str]
    kind: str
    distance_m: float
    area_m2: float = 0.0
    overlap_m3: float = 0.0


def _boundary(model, entities):
    return set(model.getBoundary(sorted(entities), combined=False, oriented=False)) if entities else set()


def _interface(cad, a, b):
    # Compare topology of disposable fragments. An isolated edge or vertex
    # never constitutes permission to conduct across an interface.
    occ = cad.occ
    copies = occ.copy([(3, a), (3, b)])
    discard = copies
    try:
        discard, owners = occ.fragment(copies[:1], copies[1:])
        occ.synchronize()
        first, second = ({e for e in group if e[0] == 3} for group in owners)
        if not first or not second:
            raise ValueError("Boolean contact probe lost a solid.")
        if first & second:
            raise ValueError("Ambiguous common volume during contact probe.")
        for kind in ("face", "edge", "point"):
            first = _boundary(cad.model, first)
            second = _boundary(cad.model, second)
            shared = first & second
            if shared:
                area = sum(occ.getMass(2, t) for _, t in shared) * cad.unit**2 if kind == "face" else 0.0
                if kind == "face" and not 0 < area < float("inf"):
                    raise ValueError("Invalid shared face area.")
                return kind, area
        return "unresolved", 0.0
    finally:
        occ.remove(discard, recursive=True)
        occ.synchronize()


def classify_contacts(*, cad, parts, tolerance_m=0.0):
    """Map unique part names to single solid tags in a fresh OCC model.

    The tolerance flags near clearances for review. It never grants a bond.
    """
    if isinstance(tolerance_m, bool) or not isinstance(tolerance_m, Real) or not 0 <= tolerance_m < float("inf"):
        raise ValueError("Use a nonnegative finite tolerance in metres.")
    cad.occ.synchronize()
    if not parts or any(not isinstance(n, str) or not n.strip() for n in parts) or len(set(parts.values())) != len(parts) or set(parts.values()) != {v for _, v in cad.model.getEntities(3)}:
        raise ValueError("Assign each solid exactly once.")
    names = list(parts)
    overlaps = {(names[i], names[j]): v * cad.unit**3 for i, j, v in cad.interferences(groups=[[tag] for tag in parts.values()])}
    result = []
    for pair in combinations(names, 2):
        a, b = map(parts.get, pair)
        if pair in overlaps:
            result.append(Contact(pair, "overlap", 0.0, overlap_m3=overlaps[pair]))
            continue
        d = cad.occ.getDistance(3, a, 3, b)[0] * cad.unit
        if not isfinite(d) or d < 0:
            raise ValueError("Invalid OCC distance.")
        if d > 0:
            result.append(Contact(pair, "near" if d <= tolerance_m else "clearance", d))
        else:
            kind, area = _interface(cad, a, b)
            result.append(Contact(pair, kind, d, area))
    return tuple(result)


@contextmanager
def boolean_guard(cad, parts, tolerance_m):
    """Scope fuzzy fragmentation and reject settings that could consume a gap."""
    if tolerance_m is None:
        yield
        return
    if isinstance(tolerance_m, bool) or not isinstance(tolerance_m, Real) or not 0 < tolerance_m < float("inf"):
        raise ValueError("Use a positive finite Boolean tolerance in metres.")
    value = tolerance_m / cad.unit
    if value < 1e-7:
        raise ValueError("Boolean tolerance below OCC resolution. Rescale model units.")
    for _, edge in cad.model.getEntities(1):
        length = cad.occ.getMass(1, edge)
        if not isfinite(length) or 0 < length <= 4 * value:
            raise ValueError("Boolean tolerance could remove a short edge.")
    pairs = classify_contacts(cad=cad, parts=parts, tolerance_m=4 * tolerance_m)
    if any(p.kind in ("near", "overlap", "unresolved") for p in pairs):
        raise ValueError("Boolean tolerance risks a clearance or ambiguous contact.")
    option = cad.gmsh.option
    key = "Geometry.ToleranceBoolean"
    old = option.getNumber(key)
    try:
        option.setNumber(key, value)
        yield
    finally:
        option.setNumber(key, old)
