"""Ownership, layout and boundary checks for the native grid map."""

import numpy as np
import pytest

from OptiFEM import _native


def test_lattice_map():
    points = np.array([[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [-0.5, -0.5, 0.5]])
    points.flags.writeable = False
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 3]], dtype=np.uint32)
    domain = (1, 1, 1)
    shape = (5, 3, 5)
    ids, weights = _native.lattice_map(points, cells.copy(), domain, shape)
    assert ids.shape == (5, 3, 5) and weights.shape == (5, 3, 5, 4)
    assert ids.flags.owndata and weights.flags.owndata
    assert ids.dtype == np.uint32 and weights.dtype == np.float32
    assert ids[1, 1, 1] == 0
    np.testing.assert_array_equal(weights[1, 1, 1], [0, 0.25, 0.5, 0.25])
    assert ids[-1, -1, -1] == 0xFFFFFFFF
    assert not weights[-1, -1, -1].any()
    for bad in (points[::-1], points.astype(np.float32)):
        with pytest.raises(TypeError):
            _native.lattice_map(bad, cells, domain, shape)
    for bad in (cells + 1, cells.ravel()):
        with pytest.raises(ValueError):
            _native.lattice_map(points, bad, domain, shape)
    with pytest.raises(ValueError):
        _native.lattice_map(points, cells, domain, (0, 2, 2))
    empty, zeros = _native.lattice_map(points, cells[:0], domain, shape)
    assert np.all(empty == 0xFFFFFFFF) and not zeros.any()
