"""Normal extrusion geometry, collision rejection and annular current."""

import numpy as np
import pytest

from OptiFEM.hybrid import assemble_diffusion, solve_diffusion
from OptiFEM.prism_layers import prism_layers


SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float)
FACES = np.array([[0, 1, 2], [0, 2, 3]])


@pytest.mark.parametrize("scale", [1, 1e-6, 1e-9])
@pytest.mark.parametrize("side", ["positive", "negative"])
def test_wall_stack(scale, side):
    result = prism_layers(points=SQUARE * scale, triangles=FACES, first=scale * 0.05, count=3, growth=1.5, side=side)
    mesh = result.mesh
    np.testing.assert_allclose(np.diff(result.offsets), scale * 0.05 * 1.5 ** np.arange(3), atol=0)
    assert result.min_normal_spacing == pytest.approx(scale * 0.05, rel=1e-12, abs=0)
    sign = 1 if side == "positive" else -1
    np.testing.assert_allclose(mesh.points[mesh.end, 2], sign * result.offsets[-1], atol=0)
    np.testing.assert_array_equal(result.parent_faces, [0, 1, 0, 1, 0, 1])
    np.testing.assert_array_equal(mesh.blocks[0].intervals, [0, 0, 1, 1, 2, 2])
    _, load, volumes = assemble_diffusion(mesh=mesh, source=1)
    assert load.sum() == pytest.approx(scale**2 * result.offsets[-1], rel=1e-12, abs=0)
    assert 0 < result.min_jacobian <= 2 * volumes.min() * (1 + 1e-12)
    conductivity = np.array([1.0, 5.0, 2.0])
    field = solve_diffusion(mesh=mesh, conductivity=conductivity[mesh.blocks[0].intervals])
    expected = scale**2 / (np.diff(result.offsets) / conductivity).sum()
    assert field.residual[mesh.end].sum() == pytest.approx(expected, rel=1e-10, abs=0)


def test_annular_conductance():
    errors = []
    for n in (8, 16, 32):
        theta = np.arange(n) * 2 * np.pi / n
        points = np.column_stack((np.tile(np.cos(theta), 2), np.tile(np.sin(theta), 2), np.repeat([0.0, 1.0], n)))
        i = np.arange(n)
        j = (i + 1) % n
        faces = np.vstack((np.column_stack((i, j, j + n)), np.column_stack((i, j + n, i + n))))
        result = prism_layers(points=points, triangles=faces, first=0.5 / (n // 4), growth=1, count=n // 4)
        mesh = result.mesh
        np.testing.assert_allclose(np.linalg.norm(mesh.points[mesh.end, :2], axis=1), 1.5)
        field = solve_diffusion(mesh=mesh)
        errors.append(abs(field.residual[mesh.end].sum() * np.log(1.5) / (2 * np.pi) - 1))
    assert errors[2] < errors[1] / 3 < errors[0] / 9
    assert errors[-1] < 0.004


def test_shell_and_inward_fold():
    points = np.vstack((np.eye(3), -np.eye(3)))
    faces = np.array([[u, a, b] if u == 2 else [u, b, a] for u in (2, 5) for a, b in [(0, 1), (1, 3), (3, 4), (4, 0)]])
    for side, sign in [("positive", 1), ("negative", -1)]:
        result = prism_layers(points=points, triangles=faces, first=0.1, count=3, side=side)
        expected = 4 / 3 * abs((1 + sign * result.offsets[-1]) ** 3 - 1)
        assert assemble_diffusion(mesh=result.mesh)[2].sum() == pytest.approx(expected)
    with pytest.raises(ValueError, match="folded"):
        prism_layers(points=points, triangles=faces, first=0.9, count=2, side="negative")
    with pytest.raises(ValueError, match="orientation"):
        prism_layers(points=points, triangles=faces[:, ::-1], first=0.1, count=2)


def test_warped_shared_sides():
    points = np.vstack((SQUARE, [0.5, 0.5, -0.2]))
    points[2, 2] = 0.2
    faces = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    result = prism_layers(points=points, triangles=faces, first=0.01, count=3)
    assert result.mesh.cell_count == 12
    assert 0 < result.min_normal_spacing < 0.01
    for a, b in zip(result.mesh.blocks[0].cells[:3], result.mesh.blocks[0].cells[1:4]):
        assert len(np.intersect1d(a, b)) == 4


def test_opposing_fronts():
    points = np.vstack((SQUARE, SQUARE + [0, 0, 1]))
    faces = np.vstack((FACES, FACES[:, ::-1] + 4))
    assert prism_layers(points=points, triangles=faces, first=0.24, count=2, growth=1).mesh.cell_count == 8
    for thickness in (0.25, 0.3):
        with pytest.raises(ValueError, match="Collision"):
            prism_layers(points=points, triangles=faces, first=thickness, count=2, growth=1)


def test_obstacle_buried_inside_prism():
    obstacle = np.array([[[0.6, 0.1, 0.1], [0.8, 0.1, 0.1], [0.7, 0.2, 0.1]]])
    with pytest.raises(ValueError, match="obstacle triangle 0"):
        prism_layers(points=SQUARE, triangles=FACES, first=0.2, count=1, obstacles=obstacle)
    assert prism_layers(points=SQUARE, triangles=FACES, first=0.09, count=1, obstacles=obstacle).mesh.cell_count == 2


def test_invalid():
    settings = dict(points=SQUARE, triangles=FACES, first=0.1, count=2)
    for option in (dict(first=0), dict(growth=0.5), dict(count=True), dict(max_cells=3), dict(side="inside"), dict(triangles=[[0, 1, 2], [3, 2, 0]]), dict(triangles=[FACES[0], FACES[1], FACES[1]]), dict(obstacles=np.zeros((1, 3, 3)))):
        with pytest.raises(ValueError):
            prism_layers(**(settings | option))
