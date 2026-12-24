"""Interrupt and resume a disk-backed multi-source solve."""

import numpy as np
import pytest
import OptiFEM as fem


def test_streaming(tmp_path):
    """Reuse the same factorization and preserve previously written columns."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(5, 4))
    matrix = mesh.stiffness() + mesh.mass()
    solver = fem.LinearSolver(matrix=matrix, method="ldlt")
    loads = np.random.default_rng(7).normal(size=(len(mesh.points), 5))
    output = np.memmap(tmp_path / "solutions", dtype=float, mode="w+", shape=loads.shape)

    def interrupt(completed):
        """Stop after the first batch."""
        assert completed == 2
        raise InterruptedError

    with pytest.raises(InterruptedError):
        solver.solve_into(rhs=loads, output=output, batch_size=2, progress=interrupt)
    before = output[:, :2].copy()
    stops = []
    solver.solve_into(rhs=loads, output=output, batch_size=2, start=2, progress=stops.append)
    assert stops == [4, 5]
    np.testing.assert_array_equal(output[:, :2], before)
    np.testing.assert_allclose(matrix @ output, loads, atol=1e-12)
    with pytest.raises(ValueError):
        solver.solve_into(rhs=loads, output=loads)
