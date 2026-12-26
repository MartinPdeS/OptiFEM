"""Series resistance and unilateral contact on two unit-aspect blocks."""

import numpy as np
import pytest
from OptiFEM import CAD
from OptiFEM.contact import solve_contact


@pytest.fixture(scope="module")
def blocks():
    pytest.importorskip("gmsh")
    pytest.importorskip("scipy")
    with CAD() as cad:
        left = cad.occ.addBox(0, 0, 0, 1, 1, 1)
        right = cad.occ.addBox(1, 0, 0, 1, 1, 1)
        return cad.mesh(regions={"left": [left], "right": [right]}, spacing=0.4)


@pytest.mark.parametrize("physics", ["thermal", "electrical"])
@pytest.mark.parametrize("resistance", [0, 1e-6])
def test_series(blocks, physics, resistance):
    result = solve_contact(space=blocks, physics=physics, properties=[1, 2], axis=0, load=1, interfaces={(0, 1): resistance})
    assert result["reaction"] == pytest.approx(1e-12 / (1.5e-6 + resistance))


@pytest.mark.parametrize("law", ["bonded", "frictionless"])
def test_pressure(blocks, law):
    settings = dict(space=blocks, physics="mechanical", properties=[[1e9, 0], [2e9, 0]], axis=0, interfaces={(0, 1): law})
    result = solve_contact(**settings, load=1e-9)
    assert result["reaction"] == pytest.approx(1e-6 / 1.5, rel=1e-4)
    if law == "frictionless":
        assert result["interfaces"][0, 1] == pytest.approx(1e6 / 1.5, rel=1e-4)
        assert abs(solve_contact(**settings, load=-1e-9, slide=1e-9)["reaction"]) < 1e-14
        assert abs(solve_contact(**settings, load=0, slide=1e-9)["reaction"]) < 1e-14


def test_unrestrained_middle():
    """Reject a free middle layer instead of reporting a singular slip solution."""
    pytest.importorskip("gmsh")
    pytest.importorskip("scipy")
    with CAD() as cad:
        regions = {str(i): [cad.occ.addBox(i, 0, 0, 1, 1, 1)] for i in range(3)}
        space = cad.mesh(regions=regions, spacing=0.45)
    with pytest.raises(ValueError, match="end support"):
        solve_contact(space=space, physics="mechanical", properties=[[1e9, 0]] * 3, axis=0, load=1e-9, interfaces={(0, 1): "frictionless", (1, 2): "frictionless"})


def test_interface_drop(blocks):
    """Check nodal jumps, signed current density and the ideal-bond limit."""
    result = solve_contact(space=blocks, physics="electrical", properties=[1, 2], axis=0, load=1, interfaces={(0, 1): 1e-6})
    on_plane = np.isclose(blocks.points[result["vertices"], 0], 1e-6, atol=1e-15)
    for region, expected in enumerate((0.4, 0.8)):
        assert np.allclose(result["values"][on_plane & (result["regions"] == region)], expected)
    assert result["interfaces"][0, 1] == pytest.approx(-4e5)
    with pytest.raises(ValueError, match="negative"):
        solve_contact(space=blocks, physics="electrical", properties=[1, 2], axis=0, load=1, interfaces={(0, 1): -1})
