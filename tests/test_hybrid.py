"""Conservation and analytical verification of the mixed scalar space."""

from collections import Counter
import numpy as np
import pytest
from OptiFEM.hybrid import mapped_mesh, assemble_diffusion, solve_diffusion, wall_axis


def test_wall_axis():
    for layers in (1, 3):
        x = wall_axis(length=1.0, first=0.01, layers=layers, growth=2, interior=4)
        widths = np.diff(x)
        assert len(widths) == 2 * layers + 4
        np.testing.assert_allclose(widths[:layers], 0.01 * 2 ** np.arange(layers))
        np.testing.assert_allclose(widths, widths[::-1])
    with pytest.raises(ValueError, match="collide"):
        wall_axis(length=1, first=0.2, layers=2, growth=2, interior=1)


@pytest.mark.parametrize("scale", [1, 1e-6])
@pytest.mark.parametrize("transition", [None, 0, 1, 2])
@pytest.mark.parametrize("ring", [True, False])
def test_column(transition, scale, ring):
    z = np.array([0, 0.1, 0.4, 1]) * scale
    m = mapped_mesh(x=np.array([1, 1.25, 2]) * scale, y=None if ring else [0, scale, 2 * scale], sectors=12 if ring else None, z=z, transition=transition)
    area = (9 if ring else 2) * scale**2
    k = np.array([1.0, 10.0, 2.0])
    conductivity = np.concatenate([k[b.intervals] for b in m.blocks])
    matrix, load, volume = assemble_diffusion(mesh=m, conductivity=conductivity, source=3.0)
    assert volume.sum() == pytest.approx(area * scale, rel=1e-12, abs=0)
    assert load.sum() == pytest.approx(3 * area * scale, rel=1e-12, abs=0)
    assert np.all(volume > 0)
    np.testing.assert_allclose(m.points.T @ (matrix @ m.points), np.eye(3) * area * (k @ np.diff(z)), rtol=1e-11, atol=scale**3 * 1e-10)
    r = solve_diffusion(mesh=m, conductivity=conductivity, rtol=1e-12)
    resistance = np.r_[0, np.cumsum(np.diff(z) / k)]
    exact = np.interp(m.points[:, 2], z, resistance) / resistance[-1]
    np.testing.assert_allclose(r.values, exact, atol=1e-10)
    assert r.residual[m.end].sum() == pytest.approx(area / resistance[-1], rel=1e-10, abs=0)
    assert r.residual.sum() == pytest.approx(0, abs=1e-9 * scale)


def test_radial_convergence():
    errors = []
    for n in (8, 16, 32):
        m = mapped_mesh(x=np.linspace(1.0, 2.0, n // 2 + 1), y=None, sectors=n)
        r = solve_diffusion(mesh=m)
        current = r.residual[m.end].sum()
        errors.append(abs(current * np.log(2) / (2 * np.pi) - 1))
    assert errors[0] > errors[1] > errors[2] and errors[-1] < 0.005


def test_interior_matching():
    mesh = mapped_mesh(x=[0, 0.5, 1], y=[0, 0.5, 1], z=[0, 0.3, 0.5, 1], transition=1)
    faces = {
        "hex": [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
        "prism": [(0, 1, 2), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)],
        "tet": [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
        "pyramid": [(0, 1, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
    }
    assert {b.kind for b in mesh.blocks} == set(faces)
    counts = Counter(tuple(sorted(c[list(f)])) for b in mesh.blocks for c in b.cells for f in faces[b.kind])
    for key, count in counts.items():
        v = mesh.points[list(key)]
        exterior = np.any(np.all(v == 0, axis=0) | np.all(v == 1, axis=0))
        assert count == (1 if exterior else 2)


def test_budget_and_invalid():
    for opts in [dict(sectors=2, y=None), dict(x=[0, -1]), dict(transition=2), dict(max_cells=2), dict(x=[1, np.nan])]:
        with pytest.raises(ValueError):
            mapped_mesh(**(dict(x=[1, 2], y=[0, 1], z=[0, 1, 2], transition=0) | opts))
    m = mapped_mesh(x=[0, 1], y=[0, 1])
    with pytest.raises(ValueError):
        assemble_diffusion(mesh=m, conductivity=-1)
    m.points[:, 0] *= -1
    with pytest.raises(ValueError, match="Inverted"):
        assemble_diffusion(mesh=m)


def test_heated_transition():
    errors = []
    for n in (4, 8, 16):
        grid = np.linspace(0, 1, n + 1)
        m = mapped_mesh(x=grid, y=grid, z=grid, transition=n // 2)
        r = solve_diffusion(mesh=m, source=2.0, end=0.0, rtol=1e-12)
        z = m.points[:, 2]
        errors.append(np.max(np.abs(r.values - z * (1 - z))))
        assert r.residual[m.start].sum() == pytest.approx(-1, abs=1e-10)
        assert r.residual[m.end].sum() == pytest.approx(-1, abs=1e-10)
    assert errors[2] < errors[1] / 3 < errors[0] / 9
