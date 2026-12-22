"""Independent checks for weak forms, mixed fields and affine constraints."""

import numpy as np
import pytest
import OptiFEM as fem


@pytest.mark.parametrize("dimension", [2, 3])
def test_local_operators(dimension):
    """Check signs, component ordering, cell weights and exact mass moments."""
    mesh = fem.rectangle_mesh(size=(2, 3), shape=(3, 2)) if dimension == 2 else fem.box_mesh(size=(2, 3, 4), shape=(3, 2, 2))
    basis = fem.AffineElements(space=mesh)
    fields = fem.MixedSpace(space=mesh, fields={"u": 1, "v": dimension})
    weights = np.linspace(1, 2, len(mesh.cells))[::-1] * (1 + 2j)
    tensor = np.arange(dimension**2).reshape(dimension, dimension) + 1
    blocks = {("u", "u"): basis.bilinear(test="gradient", trial="gradient", coefficient=weights[:, None, None] * tensor), ("v", "v"): basis.bilinear(test="vector", trial="vector", coefficient=tensor), ("u", "v"): basis.bilinear(test="value", trial="divergence", coefficient=weights)}
    matrix = fields.assemble(blocks=blocks).toarray()
    count = len(mesh.points)
    np.testing.assert_allclose(matrix[:count, :count], basis.tensor_stiffness(tensor=weights[:, None, None] * tensor).toarray(), atol=1e-12)
    np.testing.assert_allclose(matrix[count:, count:], np.kron(tensor, mesh.mass().toarray()), atol=1e-14)
    vector = mesh.points @ tensor.T
    np.testing.assert_allclose(matrix[:count, count:] @ vector.T.ravel(), np.trace(tensor) * mesh.integral_weights(coefficient=weights), atol=1e-12)
    curl = basis.bilinear(test="curl", trial="curl")
    local = vector[mesh.cells].transpose(0, 2, 1).reshape(len(mesh.cells), -1)
    expected = (tensor[1, 0] - tensor[0, 1]) ** 2
    if dimension == 3:
        expected += (tensor[2, 1] - tensor[1, 2]) ** 2 + (tensor[0, 2] - tensor[2, 0]) ** 2
    np.testing.assert_allclose(np.einsum("ti,tij,tj->t", local, curl, local), mesh.measures * expected, rtol=1e-10)


@pytest.mark.parametrize("order", [1, 2])
def test_integrals(order):
    """Integrate affine data on a box and its six faces."""
    mesh = fem.box_mesh(size=(2, 3, 4), shape=(3, 2, 2), order=order)
    for boundary, measure in [(False, 24), (True, 52)]:
        weights = mesh.integral_weights(boundary=boundary, coefficient=2j)
        np.testing.assert_allclose(weights @ mesh.points, 2j * measure * np.array([1, 1.5, 2]))
    fields = fem.MixedSpace(space=mesh, fields={"p": 1, "v": 3})
    load = fields.load(sources={"p": 2, "v": [1, 2j, 3]})
    np.testing.assert_allclose(load[fields.dofs(field="v")].sum(axis=0), [24, 48j, 72])
    np.testing.assert_allclose(load[fields.dofs(field="p")].sum(), 48)


def test_constraint_projection():
    """Compare tied complex rows and nonzero offsets to a dense adjoint projection."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(2, 2))
    matrix = mesh.stiffness() + mesh.mass()
    n = len(mesh.points)
    system = fem.ConstrainedSystem(matrix=matrix, dofs=[0, 1, 2], masters=[-1, 4, 4], values=[3, 1j, 0], weights=[1, 1j, -2])
    prolongation = np.eye(n, dtype=complex)[:, 3:]
    prolongation[1:3, 1] = [1j, -2]
    offset = np.zeros(n, dtype=complex)
    offset[:2] = [3, 1j]
    dense = matrix.toarray()
    adjoint = prolongation.conj().T
    for loads in (np.arange(n * 4).reshape(n, 4)[:, ::2], np.ones((n, 1)) * 2j):
        result = system.solve(rhs=loads)
        reference = np.linalg.solve(adjoint @ dense @ prolongation, adjoint @ (loads - (dense @ offset)[:, None]))
        np.testing.assert_allclose(result.values, prolongation @ reference + offset[:, None], atol=1e-12)
        np.testing.assert_allclose(result.residual, dense @ result.values - loads, atol=1e-12)
        assert np.max(result.relative_residual) < 1e-12
    fixed = fem.ConstrainedSystem(matrix=matrix, dofs=np.arange(n), values=1j).solve(rhs=np.zeros(n))
    np.testing.assert_array_equal(fixed.values, 1j)
    np.testing.assert_array_equal(fixed.relative_residual, [0])


def test_convergence():
    """Measure second-order nodal RMS convergence for a sine Poisson mode."""
    errors = []
    for divisions in (8, 16, 32):
        mesh = fem.rectangle_mesh(size=(1, 1), shape=(divisions, divisions))
        basis = fem.AffineElements(space=mesh)
        operator = basis.assemble(local=basis.bilinear(test="gradient", trial="gradient"))
        exact = np.prod(np.sin(np.pi * mesh.points), axis=1)
        system = fem.ConstrainedSystem(matrix=operator, dofs=np.unique(mesh.boundary_facets), method="cg", preconditioner="jacobi")
        result = system.solve(rhs=mesh.mass() @ (2 * np.pi**2 * exact))
        errors.append(np.sqrt(np.mean((result.values - exact) ** 2)))
        assert result.relative_residual[0] < 1e-9
    assert np.all(np.array(errors[:-1]) / errors[1:] > 3.5)


def test_validation():
    """Reject invalid field dimensions, operators, tie chains and invalid loads."""
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(2, 2))
    basis = fem.AffineElements(space=mesh)
    fields = fem.MixedSpace(space=mesh, fields={"u": 1, "v": 2})
    for invalid in ({}, {"a": True}, {"a": -1}):
        with pytest.raises(ValueError):
            fem.MixedSpace(space=mesh, fields=invalid)
    for block in (mesh.mass(), np.zeros((1, 3, 6))):
        with pytest.raises(ValueError):
            fields.assemble(blocks={("u", "v"): block})
    for settings in (dict(dofs=[1, 1]), dict(dofs=[-1]), dict(dofs=[1], masters=[1]), dict(dofs=[1, 2], masters=[2, 3]), dict(dofs=[1], values=np.nan), dict(dofs=[1], weights=[1, 2])):
        with pytest.raises(ValueError):
            fem.ConstrainedSystem(matrix=mesh.mass(), **settings)
    for operator, weight in (("bad", 1), ("gradient", 1), ("value", [1, 2]), ("value", np.eye(2))):
        with pytest.raises(ValueError):
            basis.bilinear(test="value", trial=operator, coefficient=weight)
    with pytest.raises(ValueError):
        fields.load(sources={"v": [1]})
    with pytest.raises(ValueError):
        fem.ConstrainedSystem(matrix=mesh.mass()).solve(rhs=[])


def test_derivative_loads():
    """Use integration by parts on a rectangle with a constant complex flux."""
    mesh = fem.rectangle_mesh(size=(2, 3), shape=(4, 3))
    fields = fem.MixedSpace(space=mesh, fields={"p": 1, "q": 2})
    elements = fem.AffineElements(space=mesh)
    blocks = {"p": elements.linear(test="gradient", source=[1j, 2]), "q": elements.linear(test="divergence", source=1)}
    load = fields.assemble_load(blocks=blocks)
    # Boundary integral of the normal, split equally between edge endpoints.
    normals = np.zeros_like(mesh.points)
    for edge in mesh.boundary_facets:
        midpoint = mesh.points[edge].mean(axis=0)
        normal = np.sign(midpoint - [1, 1.5]) * ((midpoint == 0) | (midpoint == [2, 3]))
        normals[edge] += normal * np.linalg.norm(np.diff(mesh.points[edge], axis=0)) / 2
    np.testing.assert_allclose(load[fields.dofs(field="p")], normals @ [1j, 2], atol=1e-14)
    np.testing.assert_allclose(load[fields.dofs(field="q")], normals, atol=1e-14)
    with pytest.raises(ValueError):
        fields.assemble_load(blocks={"p": blocks["q"]})
    with pytest.raises(ValueError):
        elements.linear(test="curl", source=[1, 2])


def test_scalar_vector_solve():
    """Recover a linear potential and its constant gradient on a skew triangle."""
    mesh = fem.FunctionSpace(points=[[0, 0], [2, 1], [1, 3]], cells=[[0, 1, 2]])
    fields = fem.MixedSpace(space=mesh, fields={"p": 1, "v": 2})
    elements = fem.AffineElements(space=mesh)
    gradient = elements.bilinear(test="vector", trial="gradient")
    matrix = fields.assemble(
        blocks={
            ("p", "p"): mesh.mass() + mesh.stiffness(),
            ("p", "v"): -gradient.transpose(0, 2, 1),
            ("v", "p"): -gradient,
            ("v", "v"): elements.bilinear(test="vector", trial="vector"),
        }
    )
    exact = mesh.points @ [2, -3] + 4
    load = np.zeros(fields.size)
    load[fields.dofs(field="p")] = mesh.mass() @ exact
    system = fem.ConstrainedSystem(matrix=matrix)
    result = system.solve(rhs=load)
    np.testing.assert_allclose(result.values[fields.dofs(field="p")], exact, atol=1e-12)
    np.testing.assert_allclose(result.values[fields.dofs(field="v")], np.tile([2, -3], (3, 1)), atol=1e-12)
