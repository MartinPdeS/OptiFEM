"""Regression cases for native and independent mesh checks."""

from itertools import permutations
import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.mesh_checks import quality_metrics, validate_mesh


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1.0])
def test_regular(d, scale):
    x = scale * np.vstack([np.zeros(d), np.linalg.cholesky((np.eye(d) + 1) / 2)])
    c = [list(range(d + 1))]
    result = quality_metrics(points=x, cells=c)
    for name in ("aspect_ratio", "mean_ratio", "radius_ratio", "condition", "neighbor_size_ratio"):
        assert result[name][0] == pytest.approx(1)
    assert result["scaled_jacobian"][0] == pytest.approx(np.sqrt((d + 1) / 2**d))
    assert result["skewness"][0] == pytest.approx(0)
    assert validate_mesh(points=x, cells=c)["measure"] == pytest.approx(result["signed_measure"][0], rel=2e-14, abs=0)
    with pytest.raises(ValueError, match="Negative"):
        validate_mesh(points=x, cells=[[1, 0, *range(2, d + 1)]], require_positive=True)


@pytest.mark.parametrize("d", [2, 3])
def test_neighbors(d):
    x = np.vstack([np.zeros(d), np.eye(d), -2 * np.eye(d)[-1]])
    for second in permutations([*range(d), d + 1]):
        cells = [list(range(d + 1)), list(second)]
        space = fem.FunctionSpace(points=x, cells=cells)
        result = validate_mesh(points=x, cells=cells)
        assert result["boundary_facets"] == 2 * d
        quality = quality_metrics(points=x, cells=cells, batch=1)
        np.testing.assert_allclose(quality["mean_ratio"], space.cell_quality)
        assert quality["neighbor_size_ratio"].max() == pytest.approx(2 ** (1 / d))
        for check in (validate_mesh, fem.FunctionSpace):
            with pytest.raises(ValueError, match="overlap"):
                check(points=abs(x), cells=cells)


def test_native_duplicate_and_corner_fold():
    with pytest.raises(ValueError, match="Duplicate"):
        fem.FunctionSpace(points=[[0, 0], [1, 0], [0, 1]], cells=[[0, 1, 2], [2, 1, 0]])
    # x_r at (0,0) is -0.04, all Duffy quadrature samples are positive.
    with pytest.raises(ValueError, match="folded"):
        fem.FunctionSpace(points=[[0, 0], [1, 0], [0, 1], [0.24, 0], [0.5, 0.5], [0, 0.5]], cells=[[0, 1, 2, 3, 4, 5]])


@pytest.mark.parametrize("d", [2, 3])
def test_global(d):
    x = np.vstack([np.zeros(d), np.eye(d)])
    cells = np.arange(2 * (d + 1)).reshape(2, d + 1)
    for shift in (0.1, 0.94):
        other = x * 0.1
        other[:, 0] += shift
        with pytest.raises(ValueError, match="nonconforming"):
            validate_mesh(points=np.vstack([x, other]), cells=cells)
    with pytest.raises(ValueError, match="Duplicate coordinates"):
        validate_mesh(points=np.vstack([x, x]), cells=cells)
    with pytest.raises(ValueError, match="gaps"):
        validate_mesh(points=x, cells=cells[:1], expected_measure=1)
    x[-1] = 0.25
    x[-1, -1] = 0
    with pytest.raises(ValueError, match="Degenerate"):
        validate_mesh(points=x, cells=cells[:1])


def test_hanging_and_crossing():
    for other in ([[0.5, 0], [1, -1], [0, -1]], [[0.2, -1], [0.3, -1], [0.3, 1]]):
        with pytest.raises(ValueError, match="hanging"):
            validate_mesh(points=[[0, 0], [1, 0], [0, 1], *other], cells=[[0, 1, 2], [3, 4, 5]])
    with pytest.raises(ValueError, match="nonconforming"):
        validate_mesh(points=[[0, 0], [1, 0], [0, 1], [0.25, 0.25], [0.5, 0.25]], cells=[[0, 1, 2], [0, 3, 4]])


def test_native_outputs():
    box = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    sample = fem.Sample(size=(1, 1, 1))
    sample.add_layer(name="top", thickness=0.25)
    for mesh in (box, box.refine(marked=[0, 5]), sample.mesh(resolution=0.5, optimize=1)):
        validate_mesh(points=mesh.points, cells=mesh.cells, require_positive=True, expected_measure=1)


def test_surface_validation(tmp_path):
    from OptiFEM.mesh_checks import validate_surface

    v = np.vstack([np.zeros(3), np.eye(3)])
    tet = v[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    assert validate_surface(triangles=tet) == dict(vertices=4, edges=6, faces=4, shells=1, reversed_shell_seeds=[])
    assert validate_surface(triangles=np.vstack([tet, tet + 2]))["shells"] == 2
    for other, error in [(tet + 0.15, "Self-intersection"), (tet, "Duplicate"), (-tet, "Non-manifold")]:
        with pytest.raises(ValueError, match=error):
            validate_surface(triangles=np.vstack([tet, other]))
    bad = tet.copy()
    bad[0] = bad[0, ::-1]
    with pytest.raises(ValueError, match="orientation"):
        validate_surface(triangles=bad)
    path = tmp_path / "intersect.stl"
    path.write_text("".join(f"vertex {x} {y} {z}\n" for x, y, z in np.vstack([tet, tet + 0.15]).reshape(-1, 3)))
    with pytest.raises(ValueError, match="Self-intersection"):
        fem.Sample(size=(2, 2, 2)).add_stl(name="solid", path=path)


def test_closed_cube():
    from OptiFEM.mesh_checks import validate_surface

    space = fem.box_mesh(size=(1, 1, 1), shape=(3, 3, 3))
    faces = space.points[space.boundary_facets]
    reverse = np.sum(np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0]) * (faces.mean(axis=1) - 0.5), axis=1) < 0
    faces[reverse] = faces[reverse, ::-1]
    assert validate_surface(triangles=faces)["faces"] == 48


@pytest.mark.parametrize("center", [0.65 + 0.15j, 0.67 + 0j])
def test_local_fold_between_quadrature_nodes(center):
    # The Jacobian of (z-c)^2 + 0.02 conjugate(z) is
    # 4 |z-c|^2 - 0.0004. Its negative disk misses all quadrature points.
    z = np.array([0, 1, 1j, 0.5, 0.5 + 0.5j, 0.5j])
    mapped = (z - center) ** 2 + 0.02 * z.conj()
    with pytest.raises(ValueError, match="folded"):
        fem.FunctionSpace(points=np.column_stack((mapped.real, mapped.imag)), cells=[range(6)])


@pytest.mark.parametrize("d", [2, 3])
def test_projection_filter(d):
    """No conflict from the exact test may disappear in broad-phase pruning."""
    from OptiFEM.mesh_checks import _unresolved_pairs, _conflict
    from OptiFEM.predicates import _integers

    rng = np.random.default_rng(413)
    x = rng.integers(-4, 5, size=(50, d)).astype(float)
    x = np.unique(x, axis=0)
    # Oblique binary64 data as well as many ties on lattice planes.
    x[::5] += np.spacing(4.0)
    c = np.array([rng.choice(len(x), d + 1, replace=False) for _ in range(40)])
    c = c[abs(np.linalg.det(x[c[:, 1:]] - x[c[:, :1]])) > 1.0e-10]
    exact = _integers(x.tolist())
    unresolved = {tuple(sorted(pair)) for pair in _unresolved_pairs(x[c], c, exact)}
    for j in range(len(c)):
        for i in range(j):
            a, b = set(c[i]), set(c[j])
            if len(a & b) < d and _conflict(a, b, exact):
                assert (i, j) in unresolved


def test_explicit_reorientation():
    from OptiFEM.mesh_checks import orient_surface, validate_surface

    v = np.vstack([np.zeros(3), np.eye(3)])
    tet = v[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    nested = np.vstack([tet, 0.1 + tet * 0.2])
    assert validate_surface(triangles=nested)["reversed_shell_seeds"] == [4]
    nested[2] = nested[2, ::-1]
    original = nested.copy()
    fixed, report = orient_surface(triangles=nested)
    np.testing.assert_array_equal(original, nested)
    np.testing.assert_array_equal(fixed[:4], tet)
    np.testing.assert_array_equal(fixed[4:], nested[4:, ::-1])
    assert [r["face"] for r in report["changes"]] == [2, 4, 5, 6, 7]
    assert not report["after"]["reversed_shell_seeds"]
    assert not orient_surface(triangles=fixed)[1]["changes"]
    with pytest.raises(ValueError, match="Open"):
        orient_surface(triangles=nested[:-1])
