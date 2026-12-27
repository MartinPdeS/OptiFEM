"""Check compact tetrahedron incidence against direct enumeration."""

from collections import Counter
from itertools import combinations
import numpy as np
import pytest
import OptiFEM as fem


def test_random_renumbering():
    rng = np.random.default_rng(451)
    m = fem.box_mesh(size=(1, 2, 3), shape=(12, 9, 10))
    ids = rng.permutation(len(m.points))
    cells = ids[m.cells]
    rng.shuffle(cells)
    cells[::3] = cells[::3, ::-1]
    cells[::4] = cells[::4][:, [1, 0, 2, 3]]
    counts = Counter(tuple(sorted(face)) for c in cells for face in combinations(c, 3))
    expected = sorted(face for face, n in counts.items() if n == 1)
    mesh = fem.FunctionSpace(points=m.points[np.argsort(ids)], cells=cells, workers=3)
    np.testing.assert_array_equal(mesh.boundary_facets, expected)
    assert mesh.boundary_measures.sum() == pytest.approx(22)
    assert mesh.measures.sum() == pytest.approx(6)


def test_fold_and_nonmanifold():
    p = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 2], [0, 0, -1]]
    c = [[0, 1, 2, 3], [2, 1, 0, 4]]
    with pytest.raises(ValueError, match="overlapping"):
        fem.FunctionSpace(points=p[:5], cells=c)
    with pytest.raises(ValueError, match="more than two"):
        fem.FunctionSpace(points=p, cells=c + [[0, 1, 2, 5]])
