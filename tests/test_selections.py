"""Preserve physical assignments without storing mesh IDs."""

from dataclasses import asdict
import json
import pytest
import numpy as np
import OptiFEM as fem
from OptiFEM.selections import Selection


def layered(step, thickness=0.25):
    model = fem.Sample(size=(1, 1, 1))
    model.add_layer(name="top", thickness=thickness)
    return model.mesh(resolution=step)


@pytest.mark.parametrize(("kind", "entities"), [("region", ["top"]), ("boundary", ["x_min"]), ("interface", ["top", "background"]), ("edge", ["x_min", "y_min"]), ("vertex", ["x_min", "y_min", "z_max"])])
def test_remesh(kind, entities):
    original = layered(0.5)
    selected = Selection.capture(space=original, name="contact", kind=kind, entities=entities)
    saved = Selection(**json.loads(json.dumps(asdict(selected))))
    new = layered(0.25)
    ids = saved.resolve(space=new)
    assert len(ids)
    if kind == "region":
        np.testing.assert_array_equal(new.cell_labels[ids], 1)
        assert new.measures[ids].sum() == pytest.approx(0.25)
    if kind == "boundary":
        np.testing.assert_array_equal(ids, new.face_indices(name="x_min"))
    if kind == "interface":
        assert ids.shape[1] == 3
        assert np.ptp(new.points[ids, 2]) == 0
    if kind in ("region", "boundary", "interface"):
        with pytest.raises(ValueError, match="changed physical support"):
            saved.resolve(space=layered(0.25, 0.5))


def test_planar():
    def mesh(n, width=1e-9):
        return fem.rectangle_mesh(size=(width, 1e-9), shape=(n, n))

    saved = Selection.capture(space=mesh(3), name="port", kind="boundary", entities=["x_max"])
    assert len(saved.resolve(space=mesh(6))) == 6
    with pytest.raises(ValueError, match="port"):
        saved.resolve(space=mesh(6, 1.00001e-9))
    with pytest.raises(ValueError, match="Missing"):
        Selection.capture(space=mesh(4), name="heater", kind="region", entities=["missing"])
    with pytest.raises(ValueError, match="linear"):
        saved.resolve(space=mesh(4).quadratic())
