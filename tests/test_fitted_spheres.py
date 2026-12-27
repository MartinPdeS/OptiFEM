"""Geometry-driven refinement and native limits on tetrahedron counts."""

import numpy as np
import pytest
from OptiFEM import Sample
from OptiFEM.fitted_spheres import FitError, _radial_error, fitted_sphere_mesh

CASE = dict(size=(1, 1, 1), spheres={"insert": ((0.46, 0.53, 0.52), 0.24)}, resolution=1 / 6, relative_volume_error=0.008, max_deviation=0.002)


def test_full_triangle_distance():
    # The nearest point can occur on a face, an edge or a corner.
    for expected, xy in [(0, [[-0.2, -0.2], [0.2, -0.2], [0, 0.3]]), (0.2, [[0.2, -0.1], [0.2, 0.1], [0.3, 0.3]]), (0.3, [[0.3, 0], [0.4, 0], [0.3, 0.1]])]:
        t = np.column_stack([xy, np.full(3, 0.5)])[None, :, :]
        for face in (t, t[:, ::-1]):
            assert _radial_error(face) == pytest.approx(1 - np.hypot(expected, 0.5))
    assert _radial_error(np.array([[[1.0, 0, 0], [1.0, 1, 0], [1.0, 0, 1]]])) == pytest.approx(np.sqrt(2) - 1)


def test_measured_target():
    fit = fitted_sphere_mesh(**CASE)
    assert len(fit.history) > 1
    assert fit.history[0].regions[0].relative_volume_error > 0.01
    final = fit.history[-1].regions[0]
    assert final.relative_volume_error <= CASE["relative_volume_error"]
    assert final.max_deviation <= CASE["max_deviation"]
    assert final.volume == pytest.approx(4 * np.pi * 0.24**3 / 3, rel=0.008)
    assert len(fit.space.cells) == fit.history[-1].cells
    assert fit.space.region_names == ("background", "insert")


@pytest.mark.parametrize("scale", [1e-9, 1, 1e-6])
def test_local_control(scale):
    fit = fitted_sphere_mesh(size=(2 * scale, scale, scale), spheres={"A": ((0.45 * scale, 0.53 * scale, 0.51 * scale), 0.27 * scale), "B": ((1.5 * scale, 0.5 * scale, 0.5 * scale), 0.16 * scale)}, resolution=0.22 * scale, relative_volume_error=0.03, max_deviation=0.003 * scale)
    a, b = fit.history[0].regions
    end_a, end_b = fit.history[-1].regions
    assert a.max_deviation > 0.003 * scale > b.max_deviation
    assert end_a.target_spacing < a.target_spacing and end_b.target_spacing == b.target_spacing
    assert max(end_a.max_deviation, end_b.max_deviation) <= 0.003 * scale


def test_limits():
    with pytest.raises(FitError, match="pass 2") as exc:
        fitted_sphere_mesh(**CASE, max_cells=20000)
    assert len(exc.value.history) == 1
    with pytest.raises(FitError, match="insert") as exc:
        fitted_sphere_mesh(**CASE, max_passes=1)
    assert len(exc.value.history) == 1
    sample = Sample(size=(1, 1, 1))
    for value in (True, -1, 0, 1.5, 2**32):
        with pytest.raises(ValueError, match="max_cells"):
            sample.mesh(resolution=0.5, max_cells=value)
    with pytest.raises(OverflowError, match="max_cells"):
        sample.mesh(resolution=0.5, max_cells=47)
    assert len(sample.mesh(resolution=0.5, max_cells=48).cells) == 48


def test_invalid_regions():
    with pytest.raises(ValueError, match="overlap"):
        fitted_sphere_mesh(**(CASE | dict(spheres={"A": ((0.4, 0.5, 0.5), 0.2), "B": ((0.5, 0.5, 0.5), 0.2)})))
    with pytest.raises(ValueError, match="wall"):
        fitted_sphere_mesh(**(CASE | dict(spheres={"A": ((0.1, 0.5, 0.5), 0.2)})))
