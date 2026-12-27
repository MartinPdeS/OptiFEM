"""Regression cases for exact signs and simplex queries."""

from fractions import Fraction
from itertools import permutations
from math import inf, nextafter
import numpy as np
import pytest
from OptiFEM import predicates as geo


@pytest.mark.parametrize("scale", [5e-324, 1e-150, 1e-9, 1e-6, 1, 1e150, 1e308])
def test_reference_simplex(scale):
    a, b, c, d = np.vstack([np.zeros(3), np.eye(3)]) * scale
    assert geo.orient3d(a, b, c, d) == 1
    assert geo.orient3d(b, a, c, d) == -1
    assert geo.orient3d(a, b, c, a) == 0
    assert geo.point_in_tetrahedron(d, b, a, c, d)
    assert not geo.point_in_tetrahedron(-b, b, a, c, d)
    assert geo.insphere(a, b, c, d, (scale,) * 3) == 0
    assert geo.insphere(a, b, d, c, -b) == -1
    a, b, c = a[:2], b[:2], c[:2]
    assert geo.orient2d(a, b, c) == 1
    assert geo.orient2d(b, a, c) == -1
    assert geo.incircle(a, b, c, (scale, scale)) == 0
    assert geo.incircle(b, a, c, -c) == -1
    assert geo.point_in_triangle(c, a, b, c)
    assert not geo.point_in_triangle(-b, a, b, c)


def test_cancellation_and_exact_barycentric():
    m = 2.0**27
    a, b, c = (0, 0), (m, m - 1), (m + 1, m)
    assert b[0] * c[1] - b[1] * c[0] == 0
    assert geo.orient2d(a, b, c) == 1
    p = tuple((x + y) / 4 for x, y in zip(b, c))
    assert geo.barycentric(p, a, b, c) == (0.5, 0.25, 0.25)
    assert geo.point_in_triangle(p, a, b, c)
    assert not geo.point_in_triangle((p[0], nextafter(p[1], inf)), a, b, c)
    tet = [(*v, 0) for v in (a, b, c)] + [(0, 0, 1)]
    assert geo.orient3d(*tet) == 1
    assert geo.barycentric((*p, 0.25), *tet) == (0.25,) * 4
    assert not geo.point_in_tetrahedron((*p, -5e-324), *tet)


def test_exact_differences():
    # The subtraction 1 - (-2**-54) rounds to 1 in binary64.
    assert geo.orient2d((-(2.0**-54), 0), (1, 1), (2, 2)) == 1
    assert geo.orient2d((-1e308, 0), (1e308, 0), (0, 1e-300)) == 1


@pytest.mark.parametrize("dimension", [2, 3])
def test_circumcenter_distance(dimension):
    # Independent reference with exactly known center and radius.
    predicate = geo.incircle if dimension == 2 else geo.insphere
    vertices = np.vstack([np.zeros(dimension), np.eye(dimension)])
    for perm in permutations(vertices):
        for x, expected in [(0.5, 1), (nextafter(1, 0), 1), (1, 0), (nextafter(1, inf), -1)]:
            assert predicate(*perm, (x,) * dimension) == expected
    for p in np.random.default_rng(42).uniform(-1, 2, size=(100, dimension)):
        difference = Fraction(dimension, 4) - sum((Fraction(float(x)) - Fraction(1, 2)) ** 2 for x in p)
        assert predicate(*vertices, p) == (difference > 0) - (difference < 0)


def test_segments_and_triangles():
    a, b, c, d = (0, 0), (1, 0), (0, 1), (1, 1)
    assert geo.segments_intersect(a, d, b, c)
    assert geo.segments_intersect(a, b, b, d)
    assert geo.segments_intersect(a, b, a, a)
    assert geo.segments_intersect(a, b, (0.5, 0), (2, 0))
    assert not geo.segments_intersect(a, b, (2, 0), (3, 0))
    assert not geo.segments_intersect(a, b, (0.5, 5e-324), c)
    assert geo.triangles_intersect((a, b, c), (c, b, d))
    assert geo.triangles_intersect((a, b, c), ((0.1, 0.1), (0.2, 0.1), (0.1, 0.2)))
    assert not geo.triangles_intersect((a, b, c), ((0.1, 1), (1, 0.1), d))
    face = np.array([(*v, 0.0) for v in (a, b, c)])
    assert geo.triangles_intersect(face, face[::-1])
    assert not geo.triangles_intersect(face, face + (0, 0, 5e-324))
    assert geo.triangles_intersect(face, [(0.2, 0.2, -1), (0.2, 0.2, 1), (2, 2, 2)])


def test_ray():
    face = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    hit = geo.ray_triangle_intersection
    assert hit((0.5, 0.5, 1), (0, 0, -3), face) == Fraction(1, 3)
    assert hit((0, 0, 1), (0, 0, 1), face) is None
    assert hit((0, 0, 1), (0, 1, 0), face) is None
    assert hit((1, 1, 1), (0, 0, -1), face) is None
    assert hit((2, 0, 0), (-1, 0, 0), face) == 1
    assert hit((1, 1, 0), (1, 1, 0), face) is None
    assert hit((0, 0, 0), (1, 0, 0), face) == 0
    with pytest.raises(ValueError, match="nonzero"):
        hit((1, 1, 1), (0, 0, 0), face)


def test_solid_vertex_crossing():
    # A ray from the center of the octahedron goes through a shared vertex.
    x, y, z = np.eye(3)
    ring = [y, z, -y, -z, y]
    shell = [[x, a, b] for a, b in zip(ring, ring[1:])] + [[-x, b, a] for a, b in zip(ring, ring[1:])]
    assert geo.classify_solid((0, 0, 0), shell) == 1
    assert geo.classify_solid((0.25, 0.25, 0.25), shell) == 1
    assert geo.classify_solid((0, 0.5, 0.5), shell) == 0
    assert geo.classify_solid(x, shell) == 0
    assert geo.classify_solid((-2, 0, 0), shell) == -1
    assert geo.classify_solid((-2, 1, 0), shell) == -1
    assert geo.classify_solid((0, nextafter(1, inf), 0), shell) == -1
    with pytest.raises(ValueError, match="closed"):
        geo.classify_solid((0, 0, 0), shell[:-1])


def test_invalid_inputs():
    a, b, c = (0, 0), (1, 1), (2, 2)
    assert geo.orient2d(a, b, c) == 0
    for point in [(0, inf), (float("nan"), 1), (1, 2, 3), (0, 1j)]:
        with pytest.raises(ValueError, match="finite"):
            geo.orient2d(a, b, point)
    for query in [geo.point_in_triangle, geo.barycentric, geo.incircle]:
        with pytest.raises(ValueError, match="Degenerate"):
            query(a, b, c, a)
    with pytest.raises(ValueError, match="Degenerate"):
        geo.triangles_intersect([a, b, c], [a, b, c])
