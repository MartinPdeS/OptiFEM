"""Conforming quadratic patches, transfer and fluxes on native mapped blocks."""

import numpy as np
import pytest

from OptiFEM.hybrid import mapped_mesh
from OptiFEM.hybrid_quadratic import assemble_quadratic, solve_quadratic
from OptiFEM.mixed import ConstrainedSystem


def mixed(scale=1):
    return mapped_mesh(x=np.array([0, 0.4, 1]) * scale, y=np.array([0, 0.7, 1]) * scale, z=np.array([0, 0.25, 0.6, 1]) * scale, transition=1)


@pytest.mark.parametrize("scale", [1, 1e-6])
def test_full_patch(scale):
    mesh = mixed(scale)
    system = assemble_quadratic(mesh=mesh, source=-12 / scale**2)
    np.testing.assert_array_equal(system.points[: len(mesh.points)], mesh.points)
    assert {b.kind: b.cells.shape[1] for b in system.blocks} == {"hex": 27, "pyramid": 14, "tet": 10, "prism": 18}
    assert system.measures.sum() == pytest.approx(scale**3, rel=1e-13, abs=0)
    assert system.load.sum() == pytest.approx(-12 * scale, rel=1e-13, abs=0)
    x, y, z = (system.points / scale).T
    exact = 1 + x + 2 * y - z + x**2 + 2 * y**2 + 3 * z**2 + x * y - x * z + 2 * y * z
    boundary = np.flatnonzero(((system.points == 0) | (system.points == scale)).any(axis=1))
    result = ConstrainedSystem(matrix=system.matrix, dofs=boundary, values=exact[boundary]).solve(rhs=system.load)
    np.testing.assert_allclose(result.values, exact, rtol=0, atol=1e-10)
    np.testing.assert_allclose(system.matrix @ np.ones(len(x)), 0, atol=1e-12 * scale)
    np.testing.assert_allclose(system.points.T @ (system.matrix @ system.points), np.eye(3) * scale**3, atol=1e-11 * scale**3)


def test_shared_nodes():
    mesh = mapped_mesh(x=[0, 0.5, 1], y=[0, 0.5, 1], z=[0, 0.25, 0.5, 1], transition=1)
    system = assemble_quadratic(mesh=mesh)
    assert len(np.unique(system.points, axis=0)) == len(system.points)
    hexa, pyramid, tet, prism = [set(b.cells.flat) for b in system.blocks]
    # The entire 2x2 quadrilateral section contains 5x5 Q2 nodes.
    assert len(hexa & pyramid) == 25
    # The diagonals of the triangulated upper section supply the same
    # locations as quad centers. Here each is a shared P2 edge midpoint.
    assert len(prism & tet) == 25
    assert len(tet & pyramid) > 25
    np.testing.assert_array_equal(system.start, np.flatnonzero(system.points[:, 2] == 0))
    np.testing.assert_array_equal(system.end, np.flatnonzero(system.points[:, 2] == 1))


@pytest.mark.parametrize("transition", [None, 0, 1, 2])
@pytest.mark.parametrize("ring", [False, True])
def test_heating_and_reactions(transition, ring):
    mesh = mapped_mesh(x=[1, 1.5, 2], y=None if ring else [0, 1], sectors=8 if ring else None, z=[0, 0.25, 0.6, 1], transition=transition)
    solution = solve_quadratic(mesh=mesh, start=0, end=0, conductivity=2, source=4)
    z = solution.points[:, 2]
    np.testing.assert_allclose(solution.values, z * (1 - z), atol=1e-10, rtol=0)
    area = 12 * np.sin(np.pi / 4) if ring else 1
    assert solution.relative_residual < 1e-10
    for side in (solution.start, solution.end):
        assert solution.residual[side].sum() == pytest.approx(-2 * area, rel=1e-10)


def test_conductivity_jump():
    mesh = mixed()
    k = np.array([1.0, 4.0, 2.0])
    conductivity = np.concatenate([k[b.intervals] for b in mesh.blocks])
    result = solve_quadratic(mesh=mesh, conductivity=conductivity, start=0.25, end=1.25, rtol=1e-12)
    z = np.array([0, 0.25, 0.6, 1])
    resistance = np.r_[0, np.cumsum(np.diff(z) / k)]
    exact = 0.25 + np.interp(result.points[:, 2], z, resistance) / resistance[-1]
    np.testing.assert_allclose(result.values, exact, rtol=0, atol=1e-10)
    assert result.residual[result.end].sum() == pytest.approx(1 / resistance[-1], rel=1e-10)


def test_quad_source():
    mesh = mapped_mesh(x=[0, 0.2, 1], y=[0, 0.5, 1])
    result = solve_quadratic(mesh=mesh, source=2, end=0)
    x = result.points[:, 0]
    assert len(result.points) == 25
    np.testing.assert_allclose(result.values, x * (1 - x), atol=1e-11)


def test_limits():
    mesh = mapped_mesh(x=[0, 1], y=[0, 1])
    for options in (dict(max_entries=80), dict(max_dofs=8), dict(source=np.inf), dict(conductivity=0), dict(start=np.nan), dict(rtol=-1)):
        with pytest.raises(ValueError):
            solve_quadratic(mesh=mesh, **options)
    mesh.points[:, 0] *= -1
    with pytest.raises(ValueError, match="Inverted"):
        solve_quadratic(mesh=mesh)
