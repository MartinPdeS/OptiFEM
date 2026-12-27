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


def test_periodic_pair():
    def mesh(n):
        return fem.box_mesh(size=(1, 2, 3), shape=(n, n, n))

    saved = Selection.capture(space=mesh(3), name="cell", kind="periodic", entities=["x_min", "x_max"])
    space = mesh(5)
    left, right = saved.resolve(space=space).T
    assert len(left) == 25
    np.testing.assert_array_equal(space.points[left, 1:], space.points[right, 1:])
    np.testing.assert_array_equal(space.points[right, 0] - space.points[left, 0], 1)
    with pytest.raises(ValueError, match="opposite"):
        Selection.capture(space=space, name="bad", kind="periodic", entities=["x_min", "z_min"])


def test_periodic_mismatch():
    square = fem.rectangle_mesh(size=(1, 1), shape=(2, 2))
    saved = Selection.capture(space=square, name="sides", kind="periodic", entities=["x_min", "x_max"])
    p = square.points.copy()
    p[(p[:, 0] == 1) & (p[:, 1] == 0.5), 1] = 0.51
    shifted = fem.FunctionSpace(points=p, cells=square.cells)
    with pytest.raises(ValueError, match="Match refinement"):
        saved.resolve(space=shifted)
