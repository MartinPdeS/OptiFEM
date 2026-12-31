"""Optional numerical backends with independent oracles."""

import numpy as np
import pytest


@pytest.mark.parametrize("complex_system", [False, True])
def test_gradient_oracle(complex_system):
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from OptiFEM.autodiff import sparse_solve

    dtype = torch.complex128 if complex_system else torch.float64
    a = torch.tensor([2.0, -1.0, 0.1, 2.0, 2.0], dtype=dtype)
    b = torch.tensor([2.0, 3.0], dtype=dtype)
    if complex_system:
        a[1] += 0.3j
        b[0] -= 0.2j
    a.requires_grad_()
    b.requires_grad_()

    def solve(values, rhs):
        return sparse_solve(rows=[0, 0, 1, 1, 0], columns=[0, 1, 0, 1, 0], values=values, rhs=rhs)

    assert torch.autograd.gradcheck(solve, (a, b), atol=1e-7, rtol=1e-5)


def test_distributed_port():
    """Run this test collectively with mpiexec to test nontrivial partitions."""
    pytest.importorskip("mpi4py.MPI")
    pytest.importorskip("scipy")
    import OptiFEM as fem

    mesh = fem.box_mesh(size=[0.3, 0.25, 1.0], shape=(3, 3, 7))
    options = dict(mesh=mesh, wavelength=1.0, permittivity=1.2 + 0.02j)
    reference = fem.solve_maxwell_3d(**options, solver="direct")
    distributed = fem.solve_maxwell_3d(**options, solver="mpi", rtol=1e-9, restart=120)
    assert distributed.residual <= 1e-9
    np.testing.assert_allclose(distributed.electric, reference.electric, rtol=2e-6, atol=1e-7)
    np.testing.assert_allclose([distributed.s11, distributed.s21], [reference.s11, reference.s21], atol=1e-7)


def test_modal_gradient():
    torch = pytest.importorskip("torch")
    pytest.importorskip("scipy")
    import OptiFEM as fem
    from OptiFEM.autodiff import scalar_modes

    space = fem.rectangle_mesh(size=(2e-6, 1.3e-6), shape=(9, 7))
    n = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    neff, fields = scalar_modes(space=space, wavelength=1e-6, refractive_index=n, count=2)
    expected, _ = fem.solve_modes(space=space, wavelength=1e-6, refractive_index=1.7, count=2)
    np.testing.assert_allclose(neff.detach().numpy(), expected, rtol=1e-8)
    neff[0].backward()
    assert n.grad.item() == pytest.approx(1.7 / expected[0], rel=1e-8)
    values = fields.detach().numpy()
    np.testing.assert_allclose(values.T @ (space.mass() @ values), np.eye(2), atol=1e-12)
    with pytest.raises(MemoryError):
        scalar_modes(space=space, wavelength=1e-6, refractive_index=n, memory_bytes=10)
