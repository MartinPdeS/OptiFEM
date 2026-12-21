"""Constructive waveguide geometry."""

import numpy as np
import pytest
from OptiFEM.waveguide import Waveguide


@pytest.mark.parametrize(("operation", "expected"), [("union", 3), ("intersect", 1), ("subtract", 1), ("layer", 1)])
def test_overlapping_layers(operation, expected):
    """Integrate two overlapping strips in a third underlying material."""
    guide = Waveguide(size=(4, 2), background=1, resolution=8)
    guide.add_rectangle(name="base", width=4, height=2, material=1.44)
    guide.add_rectangle(name="left", width=2, height=1, position=(-0.5, 0), material=2)
    guide.add_rectangle(name="right", width=2, height=1, position=(0.5, 0), material=3)
    section = guide.mesh(region_operations=["layer", "layer", operation])
    vertices = section.space.points[section.space.cells]
    areas = abs(np.linalg.det(vertices[:, 1:] - vertices[:, :1])) / 2
    assert areas[section.labels == 2].sum() == pytest.approx(expected)
    assert areas[section.labels == 3].sum() == pytest.approx(2 if operation == "layer" else 0)
    assert not np.any(section.labels == 0)
    if operation == "layer":
        np.testing.assert_array_equal(section.labels, guide.mesh().labels)
