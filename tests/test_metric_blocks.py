"""Conforming metric bounds, wall positions and physical scalar patch tests."""

import numpy as np
import pytest

from OptiFEM.hybrid import assemble_diffusion, solve_diffusion
from OptiFEM.metric_blocks import metric_blocks, recovered_metric


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-9])
def test_bonded_layers(scale):
    planes = np.array([0, 0.49, 0.51, 1]) * scale
    layers = {("z", 0, 1): (0.02 * scale, 3, 1.3), ("z", 3, -1): (0.02 * scale, 3, 1.3)}
    fit = metric_blocks(x=[0, scale], y=[0, scale], z=planes, metric=np.diag([16, 4, 36]) / scale**2, layers=layers)
    assert fit.max_metric_length <= 1 + 1e-12
    assert fit.max_growth <= 1.5 + 1e-12
    z = fit.axes[2]
    dz = np.diff(z)
    np.testing.assert_allclose(dz[:3], scale * 0.02 * 1.3 ** np.arange(3))
    np.testing.assert_allclose(dz[-3:], dz[:3][::-1])
    assert np.count_nonzero((z > planes[1]) & (z < planes[2])) >= 1
    mesh = fit.mesh
    assert len(mesh.blocks) == 3
    for i, plane in enumerate(planes[1:-1]):
        shared = np.intersect1d(mesh.blocks[i].cells, mesh.blocks[i + 1].cells)
        np.testing.assert_array_equal(shared, np.flatnonzero(mesh.points[:, 2] == plane))
    _, _, volumes = assemble_diffusion(mesh=mesh)
    assert volumes.sum() == pytest.approx(scale**3, rel=1e-12, abs=0)
    assert volumes.min() == pytest.approx(fit.min_jacobian, rel=1e-12, abs=0)
    k = [1.0, 0.1, 2.0]
    coefficient = np.repeat(k, [len(b.cells) for b in mesh.blocks])
    result = solve_diffusion(mesh=mesh, conductivity=coefficient, rtol=1e-12)
    resistance = np.r_[0, np.cumsum(np.diff(planes) / k)]
    exact = np.interp(mesh.points[:, 2], planes, resistance) / resistance[-1]
    np.testing.assert_allclose(result.values, exact, atol=1e-9, rtol=0)
    assert result.residual[mesh.end].sum() == pytest.approx(scale**2 / resistance[-1], abs=0, rel=1e-9)


def test_rotated_metric():
    metrics = np.tile(np.eye(3), (2, 2, 2, 1, 1))
    metrics[1, 0, 1] = [[100, -24, 0], [-24, 25, 0], [0, 0, 16]]
    fit = metric_blocks(x=[0, 0.3, 1], y=[0, 0.5, 1], z=[0, 0.6, 1], metric=metrics)
    assert fit.block_shape == (2, 2, 2)
    observed = []
    for block, metric in zip(fit.mesh.blocks, metrics.reshape(-1, 3, 3)):
        edges = np.ptp(fit.mesh.points[block.cells], axis=1)
        lengths = np.linalg.eigvalsh(edges[:, :, None] * metric * edges[:, None, :])
        observed.append(np.sqrt(lengths.max()))
    assert fit.max_metric_length == pytest.approx(max(observed))
    assert max(observed) <= 1 + 1e-12


def test_solution_driven_refinement():
    settings = dict(x=[0, 1], y=[0, 1], z=[0, 0.5, 1])
    metric = np.diag([4, 4, 16])
    errors = []
    for i in range(2):
        fit = metric_blocks(**settings, metric=metric)
        field = solve_diffusion(mesh=fit.mesh, source=2, end=0)
        cells = np.vstack([b.cells for b in fit.mesh.blocks])
        z = fit.mesh.points[cells, 2].mean(axis=1)
        errors.append(np.max(abs(field.values[cells].mean(axis=1) - z * (1 - z))))
        assert fit.mesh.cell_count == (16, 80)[i]
        assert [len(a) - 1 for a in fit.axes[:2]] == [2, 2]
        metric = recovered_metric(blocks=fit, values=field.values, atol=0.002)
        np.testing.assert_allclose(metric[..., 2, 2], 375)
    np.testing.assert_allclose(errors, [0.015625, 0.000625])


def test_layer_guards():
    base = dict(x=[0, 1], y=[0, 1], z=[0, 1], metric=np.eye(3))
    for settings in (
        dict(metric=np.diag([1, 1, -1])),
        dict(metric=[[1, 1, 0], [0, 1, 0], [0, 0, 1]]),
        dict(max_cells=7),
        dict(max_cells=10, metric=np.eye(3) * 100),
        dict(layers={("x", 1, 1): (0.1, 2, 1.1)}),
        dict(layers={("z", 0, 1): (0.3, 2, 1), ("z", 1, -1): (0.3, 2, 1)}),
        dict(layers={("z", 0, 1): (0.4, 2, 1)}),
        dict(layers={("z", 0, 1): (0.4, 1, 1)}, metric=np.eye(3) * 100),
        dict(gap_intervals=False),
    ):
        with pytest.raises(ValueError):
            metric_blocks(**(base | settings))
