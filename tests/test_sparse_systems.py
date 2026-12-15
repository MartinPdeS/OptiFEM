"""Independent checks for coupled sparse operators and persistent LU solves."""

import numpy as np
import pytest
import OptiFEM


@pytest.mark.parametrize("scale", [1.0, 1 + 2j])
def test_coupled_solve(scale: complex) -> None:
    """Check block order, duplicate reduction and factor lifetime with strided data."""
    indices = np.array([1, 0, 0, 0])[::-1]
    diagonal = OptiFEM.SparseMatrix.from_coo(size=2, rows=indices, columns=[0, 0, 1, 1], values=[1, 3, 1, 2])
    coupling = OptiFEM.SparseMatrix.from_coo(size=2, rows=[0, 1], columns=[1, 0], values=[0.25, 0.5])
    matrix = OptiFEM.SparseMatrix.from_blocks(blocks=[[diagonal, coupling * scale], [coupling * -1, diagonal]])
    expected = np.array([[4, 1, 0, 0.25 * scale], [0, 2, 0.5 * scale, 0], [0, -0.25, 4, 1], [-0.5, 0, 0, 2]])
    np.testing.assert_array_equal(matrix.toarray(), expected)
    factors = matrix.factorize()
    del matrix
    loads = np.arange(24).reshape(4, 6)[::-1, ::2]
    for rhs in (loads, loads[:, 1], loads + 1j * loads[::-1]):
        solution = factors.solve(rhs=rhs)
        assert solution.shape == rhs.shape
        np.testing.assert_allclose(solution, np.linalg.solve(expected, rhs), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(expected @ solution, rhs, rtol=1e-12, atol=1e-13)
    for invalid in ([], [1, 2], np.zeros((4, 0)), np.full(4, np.nan)):
        with pytest.raises(ValueError):
            factors.solve(rhs=invalid)


def test_invalid_assembly() -> None:
    """Reject malformed sparse input before handing it to Eigen."""
    for rows in ([0.5], [-1], [2], [0, 1], [[0]], [2**40]):
        with pytest.raises(ValueError):
            OptiFEM.SparseMatrix.from_coo(size=2, rows=rows, columns=[0], values=[1])
    zero = OptiFEM.SparseMatrix.from_coo(size=2, rows=[], columns=[], values=[])
    with pytest.raises(RuntimeError, match="ingular"):
        zero.factorize()
    other = OptiFEM.SparseMatrix.from_coo(size=1, rows=[0], columns=[0], values=[1])
    for blocks in ([], [[zero, zero]], [[zero, other], [other, zero]]):
        with pytest.raises(ValueError):
            OptiFEM.SparseMatrix.from_blocks(blocks=blocks)
