"""Optional first-order PyTorch differentiation through a checked sparse solve."""

import numpy as np
from .studies import SolverPlan


def sparse_solve(*, rows, columns, values, rhs, **options):
    """Differentiate the entries and loads of a real or complex COO system.

    The solve runs on CPU in double precision. Inputs and gradients retain
    their original device. Duplicate COO contributions have independent
    pullbacks. Integer connectivity and mesh topology are fixed.
    """
    import torch
    from scipy.sparse import coo_matrix
    from torch.autograd.function import once_differentiable

    if values.dtype not in (torch.float64, torch.complex128) or rhs.dtype != values.dtype or values.device != rhs.device or values.ndim != 1 or rhs.ndim != 1:
        raise ValueError("Use compatible float64 or complex128 vectors")
    indices = []
    for array in (rows, columns):
        index = np.asarray(array.detach().cpu().numpy() if torch.is_tensor(array) else array)
        if index.dtype.kind not in "iu" or index.shape != tuple(values.shape) or not index.size or index.min() < 0 or index.max() >= len(rhs):
            raise ValueError("Invalid sparse indices")
        indices.append(index.astype(np.int64, copy=True))
    row, col = indices

    class ImplicitSolve(torch.autograd.Function):
        @staticmethod
        def forward(ctx, data, load):
            matrix = coo_matrix((data.detach().resolve_conj().cpu().numpy(), (row, col)), shape=(len(load), len(load)))
            ctx.plan = SolverPlan(matrix, **options)
            field = ctx.plan.solve(load.detach().resolve_conj().cpu().numpy())
            ctx.field = field.copy()
            return torch.from_numpy(field).to(load.device)

        @staticmethod
        @once_differentiable
        def backward(ctx, seed):
            adjoint = ctx.plan.solve(seed.detach().resolve_conj().cpu().numpy(), adjoint=True)
            entries = -adjoint[row] * ctx.field[col].conj()
            return torch.from_numpy(entries).to(seed.device), torch.from_numpy(adjoint).to(seed.device)

    return ImplicitSolve.apply(values, rhs)


def scalar_modes(*, space, wavelength, refractive_index, count=1, memory_bytes=512 * 1024**2):
    """Differentiable scalar Helmholtz eigenpairs on fixed linear triangles.

    Pass a real float64 PyTorch index on CPU or CUDA. Dirichlet walls and
    mass normalization match solve_modes. Dense reduction is for small
    cross sections only. Use isolated modes for derivatives.
    """
    import torch
    from .core.arrays import _magnitude

    wavelength = float(_magnitude(wavelength, "m"))
    n = refractive_index
    if n.dtype != torch.float64 or n.device.type not in ("cpu", "cuda") or n.shape not in ((), (len(space.cells),)) or not torch.isfinite(n).all() or torch.any(n <= 0):
        raise ValueError("Expected positive scalar or per-element float64 indices")
    if space.points.shape[1] != 2 or space.cells.shape[1] != 3 or not 0 < wavelength < np.inf:
        raise ValueError("Use linear triangles and a finite positive wavelength in metres")
    mask = np.ones(len(space.points), bool)
    mask[space.boundary_facets] = False
    free = np.flatnonzero(mask)
    size = len(free)
    if type(count) != int or not 1 <= count < size:
        raise ValueError("Select fewer modes than interior nodes")
    if type(memory_bytes) != int or 8 * (16 * size**2 + 96 * len(space.cells)) > memory_bytes:
        raise MemoryError("Dense differentiable eigensolve exceeds the estimated budget")
    k = 2 * np.pi / wavelength
    stiffness = torch.tensor(space.stiffness().to_scipy()[free, :][:, free].toarray(), device=n.device, dtype=n.dtype)
    mass = torch.tensor(space.mass().to_scipy()[free, :][:, free].toarray(), device=n.device, dtype=n.dtype)
    mapping = np.full(len(mask), -1)
    mapping[free] = np.arange(size)
    cells = torch.tensor(mapping[space.cells], device=n.device)
    rows, cols = torch.broadcast_tensors(cells[:, :, None], cells[:, None, :])
    keep = (rows >= 0) & (cols >= 0)
    weights = torch.tensor(space.measures, device=n.device, dtype=n.dtype) * n.square() / 12
    local = weights[:, None, None] * (1 + torch.eye(3, dtype=n.dtype, device=n.device))
    weighted = torch.zeros_like(mass).index_put((rows[keep], cols[keep]), local[keep], accumulate=True)
    chol = torch.linalg.cholesky(mass)
    reduced = torch.linalg.solve_triangular(chol, weighted - stiffness / k**2, upper=False)
    reduced = torch.linalg.solve_triangular(chol, reduced.T, upper=False)
    eigenvalues, modes = torch.linalg.eigh((reduced + reduced.T) / 2)
    selected = eigenvalues[-count:].flip(0)
    if torch.any(selected <= 0):
        raise ValueError("Requested modes include nonpropagating solutions")
    interior = torch.linalg.solve_triangular(chol.T, modes[:, -count:].flip(1), upper=True)
    fields = n.new_zeros((len(mask), count)).index_copy(0, torch.tensor(free, device=n.device), interior)
    return torch.sqrt(selected), fields
