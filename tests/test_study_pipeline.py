"""End-to-end sparse, coupled, binary and migration checks."""

import numpy as np
import pytest
import OptiFEM as fem
from OptiFEM.exchange import read_mphtxt, read_parameters
from OptiFEM.workflows import PhysicsBlock


def test_scalar_and_adjoint(tmp_path):
    pytest.importorskip("scipy")
    mesh = fem.rectangle_mesh(size=(1, 2), shape=(8, 7))
    mass = mesh.mass()
    a = mesh.stiffness() + 2 * mass
    b = mesh.integral_weights()
    model = fem.Model(space=mesh, matrix=a, unit="K")
    result = model.solve(b)
    assert result.verify()["passed"]
    assert not result.verify(limits={"balance": 0.01})["passed"]
    np.testing.assert_allclose(result.fields["solution"], 0.5)
    gradient = model.affine_gradient(result, objective=b, operators={"reaction": mass}, loads={"power": b})
    assert gradient == pytest.approx({"reaction": -0.5, "power": 1})
    np.testing.assert_allclose(result.plan.solve(2 * b), 1)
    assert result.plan.attempts[-1]["reused"]
    path = tmp_path / "field.csv"
    path.write_text("% x,y,T\n100,375,0.5\n700,1100,0.5\n")
    assert result.compare(path, coordinate_scale=0.001)["passed"]
    with pytest.raises(MemoryError):
        model.solve(b, memory_bytes=1)
    pytest.importorskip("h5py")
    result.export(tmp_path / "study.h5")
    with fem.ResultStore(tmp_path / "study.h5") as reader:
        assert reader.validate()["plan"]["hermitian"]
        assert reader["solution"].attrs["unit"] == "K"
        selected = list(reader.region("solution", low=[0.25, 0.25], high=[0.8, 1.3], block=7))
        assert selected
        for ids, points, v in selected:
            np.testing.assert_array_equal(points, mesh.points[ids])
            np.testing.assert_allclose(v, 0.5)


def test_solver_recovery():
    pytest.importorskip("scipy")
    a = np.diag(np.arange(1.0, 9.0)) + np.ones((8, 8))
    b = np.arange(8.0)
    model = fem.Model(matrix=a)
    result = model.solve(b, max_iterations=1, backend="cpu")
    np.testing.assert_allclose(a @ result.fields["solution"], b, atol=1e-12)
    plan = fem.SolverPlan(a, solver="cg")
    np.testing.assert_allclose(plan.solve(b), np.linalg.solve(a, b))
    with pytest.raises(ValueError):
        fem.SolverPlan(np.array([[0, 1.0], [1, 0]]), solver="cg")
    from scipy.sparse import diags

    matrix = diags([-np.ones(4095), 3 * np.ones(4096), -np.ones(4095)], [-1, 0, 1])
    plan = fem.SolverPlan(matrix, max_iterations=1)
    x = plan.solve(np.ones(4096))
    assert plan.attempts[-1]["method"] == "lu" and "error" in plan.attempts[0]
    np.testing.assert_allclose(matrix @ x, 1)
    a = np.array([[2 + 1j, 0.4j], [0.2, 3]])
    plan = fem.SolverPlan(a, solver="gmres")
    np.testing.assert_allclose(a.conj().T @ plan.solve([1, 2], adjoint=True), [1, 2])


def test_graph_and_comparison():
    model = fem.Model(blocks={"load": PhysicsBlock(lambda *_: 2.0, "W"), "rise": PhysicsBlock(lambda f, *_: 3 * f["power"], "K", {"power": "W"})}, links={"rise": {"power": "load"}})
    r = model.solve(initial={"load": 0.0, "rise": 0.0})
    assert r.verify()["passed"] and r.fields["rise"] == pytest.approx(6)
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(3, 3))
    x, y = mesh.points.T
    result = fem.compare(space=mesh, values=x - 2 * y, reference=[[0.13, 0.37, -0.61], [0.5, 0.25, 0]], atol=1e-12)
    assert result["passed"] and result["maximum"] < 1e-12
    with pytest.raises(ValueError, match="outside"):
        fem.compare(space=mesh, values=x, reference=[[2, 2, 0]])


def test_exchange():
    data = b"0 1\n1\n1 a\n1\n3 obj\n0 0 1\n4 Mesh\n4\n2\n3\n1\n0 0\n1 0\n0 2\n2\n3 edg\n2\n1\n1 2\n1\n9\n3 tri\n3\n1\n1 2 3\n1\n4\n"
    mesh, domains, facets = read_mphtxt(data=data, scale=1e-3)
    assert mesh.measures[0] == pytest.approx(1e-6)
    assert domains.tolist() == [4] and facets[9].tolist() == [[0, 1]]
    with pytest.raises(ValueError):
        read_mphtxt(data=data + b"1\n", scale=1)
    pytest.importorskip("pint")
    parsed = read_parameters(text="a 2[mm]\nb 3*a\narea a*b")
    assert parsed["area"].to("m**2").magnitude == pytest.approx(12e-6)
    with pytest.raises(ValueError):
        read_parameters(text="a exec(1)")


def test_publication(tmp_path):
    pytest.importorskip("h5py")
    path = tmp_path / "frames.h5"
    with pytest.raises(ValueError), fem.ResultStore(path, create=True) as store:
        store.put("broken", [np.nan], unit="K")
    assert not path.exists()
    with fem.ResultStore(path, create=True) as store:
        for i in range(3):
            store.append("E", i * 0.01, np.array([i * 1j]), unit="V/m")
        with pytest.raises(ValueError):
            store.append("E", 0.01, np.array([3j]), unit="V/m")
    with fem.ResultStore(path) as reader:
        assert reader.validate() == {}
        assert reader.file["frames/E/values"][2, 0] == 2j
    with pytest.raises(FileExistsError):
        fem.ResultStore(path, create=True)


def test_windows(tmp_path):
    pytest.importorskip("h5py")
    mesh = fem.box_mesh(size=(1, 2, 3), shape=(4, 4, 4))
    x, y, z = mesh.points.T
    field = x + 2 * y - 3 * z
    path = tmp_path / "test.h5"
    with fem.ResultStore(path, create=True) as store:
        store.mesh(mesh.points, mesh.cells)
        store.put("u", field, unit="K", location="node")
    with fem.ResultStore(path) as store:
        np.testing.assert_allclose(store.probe("u", [[0.4, 0.1, 0.6], [0.1, 1, 1]], block=11), [-1.2, -0.9])
        with pytest.raises(ValueError, match="outside"):
            store.probe("u", [[2, 2, 2]])
        disk = store.mapped("u", tmp_path / "u.npy")
        assert isinstance(disk, np.memmap) and not disk.flags.writeable
        np.testing.assert_array_equal(disk, field)
