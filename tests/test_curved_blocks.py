"""Annular sector verification and full-domain hex sweep rejection tests."""

from math import log, pi

import numpy as np
import pytest

from OptiFEM.curved_blocks import sweep_blocks
from OptiFEM.hybrid import assemble_diffusion, solve_diffusion
from OptiFEM.metric_blocks import metric_blocks


def sector(n, scale=1, angle=pi / 2, radius=3):
    source = metric_blocks(x=np.array([-0.5, 0, 0.5]) * scale, y=[0, 0.5 * scale], z=[0, scale], metric=np.diag([n**2, 16, n**2]) / scale**2)
    theta = source.axes[2] * (angle / scale)
    zeros = np.zeros_like(theta)
    centers = radius * scale * np.column_stack((np.cos(theta), zeros, np.sin(theta)))
    tangents = np.column_stack((-np.sin(theta), zeros, np.cos(theta)))
    return source, sweep_blocks(blocks=source, centers=centers, tangents=tangents)


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-9])
def test_shared_interface_and_volume(scale):
    source, result = sector(8, scale)
    mesh = result.mesh
    assert len(mesh.blocks) == 2
    for original, curved in zip(source.mesh.blocks, mesh.blocks):
        np.testing.assert_array_equal(original.cells, curved.cells)
        np.testing.assert_array_equal(original.intervals, curved.intervals)
    shared = np.intersect1d(mesh.blocks[0].cells, mesh.blocks[1].cells)
    assert len(shared) == len(source.axes[1]) * len(source.axes[2])
    np.testing.assert_allclose(np.linalg.norm(mesh.points[shared][:, [0, 2]], axis=1), 3 * scale, rtol=1e-14)
    _, rhs, volumes = assemble_diffusion(mesh=mesh, source=1)
    n = len(source.axes[2]) - 1
    # Geometric volume of the chordal extrusion with inner/outer
    # circumradii 2.5/3.5 and thickness 0.5.
    expected = 0.25 * (3.5**2 - 2.5**2) * scale**3 * n * np.sin(pi / (2 * n))
    assert rhs.sum() == pytest.approx(expected, rel=1e-12, abs=0)
    assert volumes.sum() == pytest.approx(expected, rel=1e-12, abs=0)
    assert 0 < result.min_jacobian <= volumes.min()


def test_annular_conductance():
    # Unit voltage drop between radial planes gives u = theta / opening.
    expected = 0.5 * log(3.5 / 2.5) / (pi / 2)
    errors = []
    for n in (4, 8, 16):
        _, result = sector(n)
        mesh = result.mesh
        solution = solve_diffusion(mesh=mesh, rtol=1e-12)
        current = solution.residual[mesh.end].sum()
        assert solution.residual[mesh.start].sum() == pytest.approx(-current, rel=1e-10)
        errors.append(abs(current - expected))
    assert errors[2] < errors[1] / 10 < errors[0] / 100
    assert errors[-1] < 6e-8


def test_transport_twist_and_scale():
    source = metric_blocks(x=[-0.1, 0, 0.1], y=[-0.1, 0.1], z=[0, 1], metric=np.diag([100, 100, 64]))
    t = source.axes[2]
    centers = np.column_stack((0.05 * t**2, 0.1 * t**2, t))
    result = sweep_blocks(blocks=source, centers=centers, twist=t * 0.2, scale=1 + t / 4)
    rotations = result.frames
    np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1), np.tile(np.eye(3), (len(t), 1, 1)), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-14)
    points = result.mesh.points.reshape(len(t), -1, 3)
    np.testing.assert_allclose((points[:, 0] + points[:, -1]) / 2, centers, atol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(points[:, 0] - centers, axis=1), np.sqrt(0.02) * (1 + t / 4))


def test_remote_self_contact():
    # All local Jacobians can remain positive when the endpoint returns
    # to the beginning. An open sweep cannot identify those end nodes.
    with pytest.raises(ValueError, match="Remote slab"):
        sector(64, angle=2 * pi)


def test_tight_bend():
    with pytest.raises(ValueError, match="Jacobian"):
        sector(8, radius=0.25)


def test_midpoint_collapse_and_bad_input():
    source = metric_blocks(x=[-1, 1], y=[-1, 1], z=[0, 1], metric=np.eye(3), gap_intervals=1)
    centers = [[0, 0, 0], [0, 0, 1]]
    # A half turn collapses the middle section despite nonzero
    # determinants at all conventional two-point Gauss positions.
    with pytest.raises(ValueError, match="Jacobian"):
        sweep_blocks(blocks=source, centers=centers, twist=[0, pi])
    for options in (dict(twist=np.nan), dict(initial_axis=[0, 0, 1]), dict(tangents=[[0, 0, 1], [0, 0, -1]]), dict(scale=0), dict(max_stations=1)):
        with pytest.raises(ValueError):
            sweep_blocks(blocks=source, centers=centers, **options)
    with pytest.raises(ValueError, match="Repeated"):
        sweep_blocks(blocks=source, centers=np.zeros((2, 3)))
    source.mesh.blocks[0].cells[0, 2] = 0
    with pytest.raises(ValueError, match="connectivity"):
        sweep_blocks(blocks=source, centers=centers)
