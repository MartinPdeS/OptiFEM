"""Scalar geometric queries on binary64 coordinates in metres.

Use for topology decisions and checking ambiguous results of bulk kernels.
Exact fallbacks refer to the supplied floating point geometry.
"""

from fractions import Fraction
from itertools import pairwise
from math import isfinite
from numbers import Real
from sys import float_info


def _points(dimension, *points):
    result = []
    for point in points:
        coords = tuple(point)
        if len(coords) != dimension or not all(isinstance(x, Real) and isfinite(x) for x in coords):
            raise ValueError(f"Expected finite real {dimension}D coordinates.")
        result.append(tuple(map(float, coords)))
    return tuple(result)


def _integers(points):
    # Every denominator is a power of two. Use one scale even for the
    # query point, so all subsequent differences and products are exact.
    ratios = [[x.as_integer_ratio() for x in point] for point in points]
    denominator = max(d for row in ratios for _, d in row)
    return tuple(tuple(n * (denominator // d) for n, d in row) for row in ratios)


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _dot(a, b):
    result = a[0] * b[0] + a[1] * b[1]
    return result if len(a) == 2 else result + a[2] * b[2]


def _cross(a, b):
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def _det(a, b, *rest):
    if not rest:
        return a[0] * b[1] - a[1] * b[0]
    return _dot(_cross(a, b), rest[0])


def _evaluate(rows, lifted):
    if not lifted:
        return _det(*rows)
    # Expand the final squared-distance column. The sign convention uses
    # the positively oriented reference simplex in both dimensions.
    value = 0
    for i, row in enumerate(rows):
        term = _dot(row, row) * _det(*rows[:i], *rows[i + 1 :])
        value += -term if i % 2 else term
    return value


def _sign(value):
    return (value > 0) - (value < 0)


def _predicate(points, lifted=False):
    origin = points[-1] if lifted else points[0]
    rows = tuple(_sub(p, origin) for p in (points[:-1] if lifted else points[1:]))
    # Degree <= 5. Restrict nonzero factors to a range where products and
    # cancelling sums stay normal (all factors are multiples of 2**-192).
    # At most 72 expanded monomials, each with < 20 roundings on its path
    # including coordinate subtraction. Bound all by the largest component.
    scales = [abs(x) for row in rows for x in row if x]
    if not scales:
        return 0
    if min(scales) >= 2.0**-140 and max(scales) <= 2.0**140:
        value = _evaluate(rows, lifted)
        bound = 4096 * float_info.epsilon * max(scales) ** (len(rows) + int(lifted))
        if abs(value) > bound:
            return _sign(value)
    # Recompute differences from the original points, before rounding.
    exact = _integers(points)
    origin = exact[-1] if lifted else exact[0]
    rows = tuple(_sub(p, origin) for p in (exact[:-1] if lifted else exact[1:]))
    return _sign(_evaluate(rows, lifted))


def orient2d(a, b, c) -> int:
    """Sign of twice the signed area. Counterclockwise is positive."""
    return _predicate(_points(2, a, b, c))


def orient3d(a, b, c, d) -> int:
    """Sign of six times the volume, positive for (0, ex, ey, ez)."""
    return _predicate(_points(3, a, b, c, d))


def _simplex_sign(vertices):
    orientation = _predicate(vertices)
    if not orientation:
        raise ValueError("Degenerate simplex. Check for repeated or affinely dependent vertices.")
    return orientation


def incircle(a, b, c, point) -> int:
    """Return +1 inside the circumcircle, 0 on it and -1 outside."""
    points = _points(2, a, b, c, point)
    return _simplex_sign(points[:-1]) * _predicate(points, lifted=True)


def insphere(a, b, c, d, point) -> int:
    """Return +1 inside the circumsphere, 0 on it and -1 outside."""
    points = _points(3, a, b, c, d, point)
    return _simplex_sign(points[:-1]) * _predicate(points, lifted=True)


def _replacements(point, vertices):
    for i in range(len(vertices)):
        yield vertices[:i] + (point,) + vertices[i + 1 :]


def _contains(point, vertices):
    orientation = _simplex_sign(vertices)
    return all(_predicate(cell) != -orientation for cell in _replacements(point, vertices))


def point_in_triangle(point, a, b, c) -> bool:
    """Return whether a 2D point belongs to the closed triangle."""
    point, *vertices = _points(2, point, a, b, c)
    return _contains(point, tuple(vertices))


def point_in_tetrahedron(point, a, b, c, d) -> bool:
    """Return whether a 3D point belongs to the closed tetrahedron."""
    point, *vertices = _points(3, point, a, b, c, d)
    return _contains(point, tuple(vertices))


def barycentric(point, *vertices) -> tuple[float, ...]:
    """Return triangle or tetrahedron weights rounded after exact division."""
    if len(vertices) not in (3, 4):
        raise ValueError("Expected a triangle in 2D or a tetrahedron in 3D.")
    points = _integers(_points(len(vertices) - 1, point, *vertices))

    def determinant(cell):
        return _det(*(_sub(p, cell[0]) for p in cell[1:]))

    denominator = determinant(points[1:])
    if denominator == 0:
        raise ValueError("Degenerate simplex has no unique barycentric coordinates.")
    return tuple(determinant(cell) / denominator for cell in _replacements(points[0], points[1:]))


def segments_intersect(a, b, c, d) -> bool:
    """Test closed segments AB and CD in 2D, including point segments."""
    a, b, c, d = _points(2, a, b, c, d)
    if any(max(i, j) < min(k, l) or max(k, l) < min(i, j) for i, j, k, l in zip(a, b, c, d)):
        return False
    return _predicate((a, b, c)) * _predicate((a, b, d)) <= 0 and _predicate((c, d, a)) * _predicate((c, d, b)) <= 0


def _edges(triangle):
    return pairwise((*triangle, triangle[0]))


def _normal(triangle):
    a, b, c = triangle
    normal = _cross(_sub(b, a), _sub(c, a))
    if not any(normal):
        raise ValueError("Degenerate surface triangle.")
    return normal


def _triangle(triangle, dimension):
    if len(triangle) != 3:
        raise ValueError("Expected three triangle vertices.")
    return _points(dimension, *triangle)


def triangles_intersect(first, second) -> bool:
    """Test closed triangles in 2D or 3D, including coplanar contact."""
    dimension = len(first[0]) if len(first) else 0
    if dimension not in (2, 3):
        raise ValueError("Expected 2D or 3D triangles.")
    points = _triangle(first, dimension) + _triangle(second, dimension)
    if dimension == 2:
        points = tuple((*p, 0.0) for p in points)
    points = _integers(points)
    left, right = points[:3], points[3:]
    normals = [_normal(left), _normal(right)]
    # Separating axes for convex polygons. Include in-plane edge normals
    # so coplanar triangles with disjoint interiors are handled too.
    edges = [[_sub(b, a) for a, b in _edges(t)] for t in (left, right)]
    axes = normals + [_cross(u, v) for u in edges[0] for v in edges[1]]
    axes.extend(_cross(n, edge) for n, group in zip(normals, edges) for edge in group)
    for axis in axes:
        projections = [_dot(axis, p) for p in points]
        if max(projections[:3]) < min(projections[3:]) or max(projections[3:]) < min(projections[:3]):
            return False
    return True


def _halfplanes(point, triangle, normal):
    for a, b in _edges(triangle):
        inward = _cross(normal, _sub(b, a))
        yield _dot(inward, _sub(point, a)), inward


def ray_triangle_intersection(origin, direction, triangle) -> Fraction | None:
    """Return the first exact t >= 0 on origin + t * direction, or None."""
    origin, direction, *vertices = _integers(_points(3, origin, direction) + _triangle(triangle, 3))
    if not any(direction):
        raise ValueError("Expected a nonzero ray direction.")
    normal = _normal(vertices)
    numerator, denominator = _dot(normal, _sub(vertices[0], origin)), _dot(normal, direction)
    if denominator:
        low = high = Fraction(numerator, denominator)
        if low < 0:
            return None
    elif numerator:
        return None
    else:
        low, high = Fraction(0), None
    # Clip against all three edge half-planes, also for coplanar rays.
    for offset, inward in _halfplanes(origin, vertices, normal):
        slope = _dot(inward, direction)
        if slope > 0:
            low = max(low, Fraction(-offset, slope))
        elif slope < 0:
            end = Fraction(-offset, slope)
            high = end if high is None else min(end, high)
        elif offset < 0:
            return None
    return low if high is None or low <= high else None


def classify_solid(point, triangles) -> int:
    """Return +1 inside, 0 on, -1 outside an embedded closed triangle shell.

    Require paired, oppositely directed edges. The caller must rule out
    self-intersection. Multiple shells use even-odd filling.
    """
    faces = [_triangle(t, 3) for t in triangles]
    edges = {edge for face in faces for edge in _edges(face)}
    if not faces or len(edges) != 3 * len(faces) or any((b, a) not in edges for a, b in edges):
        raise ValueError("Expected a closed surface with oppositely paired edges.")
    (point,) = _points(3, point)
    crossings = 0
    boundary = False
    for face in faces:
        p, *vertices = _integers((point, *face))
        normal = _normal(vertices)
        distance = _dot(normal, _sub(vertices[0], p))
        if not distance:
            if all(value >= 0 for value, _ in _halfplanes(p, vertices, normal)):
                boundary = True
        elif distance * normal[0] > 0:
            # Positive x ray. Orient the yz projection counterclockwise.
            # Perturb the projected point by (+epsilon, +epsilon**2)
            # symbolically to resolve hits on shared edges and vertices.
            if normal[0] < 0:
                vertices.reverse()
            for a, b in _edges(vertices):
                y, z = _sub(b[1:], a[1:])
                side = _det((y, z), _sub(p[1:], a[1:]))
                if (side, -z, y) < (0, 0, 0):
                    break
            else:
                crossings += 1
    return 0 if boundary else 1 if crossings % 2 else -1
