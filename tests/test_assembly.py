"""Linear simplex identities and Python/C++ buffer contracts."""

import gc
import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM import _native


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("reverse", [True, False])
def test_simplex(dimension, reverse):
    """Integrate constants and linear functions under either orientation."""
    points = np.vstack((np.zeros(dimension), np.eye(dimension))) * 2e-6
    cells = np.arange(dimension + 1)[None, :]
    if reverse:
        cells = cells[:, ::-1]
    space = fem.FunctionSpace(points=points, cells=cells)
    points[:] = 0
    volume = (2e-6) ** dimension / (2 if dimension == 2 else 6)
    stiffness = space.stiffness().toarray()
    np.testing.assert_allclose(space.measures, [volume], atol=0)
    np.testing.assert_allclose(stiffness.sum(axis=1), 0, atol=1e-14)
    np.testing.assert_allclose(space.points.T @ stiffness @ space.points, volume * np.eye(dimension), atol=0)
    expected = volume * (1 + np.eye(dimension + 1)) / ((dimension + 1) * (dimension + 2))
    np.testing.assert_allclose(space.mass().toarray(), expected, atol=0)
    assert not space.cells.flags.writeable


def test_shared_edges():
    """Only exterior edges contribute to boundary integrals."""
    space = fem.FunctionSpace(points=[[0, 0], [1, 0], [1, 1], [0, 1]], cells=[[0, 1, 2], [0, 2, 3]])
    assert space.boundary_facets.shape == (4, 2)
    assert space.boundary_mass().sum() == pytest.approx(4)
    assert space.mass(coefficient=[2, 4]).sum() == pytest.approx(3)
    assert space.stiffness(coefficient=[2, 4])[0, 1] == pytest.approx(-1)
    with pytest.raises(ValueError):
        space.mass(coefficient=[1])
    np.testing.assert_allclose(space.stiffness(coefficient=1j).toarray(), 1j * space.stiffness().toarray())


@pytest.mark.parametrize("cells", [[[0, 0, 1]], [[0, 1, -1]], [[0, 1, 4]], [[0, 1]], np.empty((0, 3), dtype=int)])
def test_bad_mesh(cells):
    """Reject invalid simplex connectivity before returning a matrix."""
    with pytest.raises(ValueError):
        fem.FunctionSpace(points=np.eye(3, 2), cells=cells)


def test_native_storage():
    """Results own their buffers and strict native calls reject unsafe layouts."""
    points = np.eye(3, 2)
    points.flags.writeable = False
    cells = np.array([[0, 1, 2]], dtype=np.int64)
    measures, stiffness = _native.elements(points, cells.copy())
    assert measures.flags.owndata and stiffness.flags.owndata
    for invalid in [points[::-1], points.astype(np.float32)]:
        with pytest.raises(TypeError):
            _native.elements(invalid, cells)
    unaligned = np.ndarray((3, 2), dtype=float, buffer=bytearray(49), offset=1)
    with pytest.raises(ValueError, match="Unaligned"):
        _native.elements(unaligned, cells)
    with pytest.raises(ValueError):
        _native.elements(points.ravel(), cells)
    with pytest.raises(TypeError):
        fem.FunctionSpace(points=points, cells=cells.astype(float))
    del points, cells
    gc.collect()
    assert measures[0] == pytest.approx(0.5)
    assert stiffness[0, 0, 0] == pytest.approx(0.5)
