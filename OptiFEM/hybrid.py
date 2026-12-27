"""Conforming tensor, wedge and pyramid meshes for scalar steady diffusion."""

from dataclasses import dataclass
from itertools import product
from numbers import Integral, Real

import numpy as np

from .mixed import ConstrainedSystem
from .space import SparseMatrix


@dataclass(frozen=True)
class Block:
    kind: str
    cells: np.ndarray
    intervals: np.ndarray


@dataclass(frozen=True)
class HybridMesh:
    """Ordered blocks. Cell fields concatenate blocks in this order."""

    points: np.ndarray
    blocks: tuple[Block, ...]
    start: np.ndarray
    end: np.ndarray

    @property
    def cell_count(self):
        return sum(len(b.cells) for b in self.blocks)


def _axis(values):
    x = np.asarray(values)
    if x.ndim != 1 or len(x) < 2 or x.dtype.kind not in "iuf":
        raise ValueError("Expected at least two real coordinates.")
    x = x.astype(float)
    if not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 32 * np.finfo(float).eps * np.max(abs(x))):
        raise ValueError("Coordinates must be finite, increasing and numerically distinct.")
    return x


def wall_axis(*, length, first, layers, growth, interior):
    """Symmetric first-cell spacing with geometric growth at both walls."""
    if any(isinstance(i, bool) or not isinstance(i, Integral) or not 1 <= i <= 1000000 for i in (layers, interior)) or any(isinstance(v, bool) or not isinstance(v, Real) or not 0 < v < np.inf for v in (length, first, growth)) or growth < 1:
        raise ValueError("Check positive layer settings and growth >= 1.")
    with np.errstate(over="ignore"):
        edge = np.cumsum(float(first) * np.power(float(growth), np.arange(layers)))
    if 2 * edge[-1] >= length:
        raise ValueError("Opposing layers collide. Reduce first spacing, growth or count.")
    return _axis(np.r_[0, edge[:-1], np.linspace(edge[-1], length - edge[-1], interior + 1), length - edge[-2::-1] if layers > 1 else [], length])


def mapped_mesh(*, x, y, z=None, sectors=None, transition=None, max_cells=500000):
    """Make Cartesian quads or a sweep. With sectors, x is radius and y must be None.

    Supply a zero-based axial interval for the hex-to-prism transition.
    Use transition=None for all hexes. SI lengths, angles implicit.
    """
    x = _axis(x)
    ring = sectors is not None
    if ring:
        if y is not None or x[0] <= 0 or isinstance(sectors, bool) or not isinstance(sectors, Integral) or sectors < 3:
            raise ValueError("Use positive radii, y=None and at least three angular sectors.")
        ny = int(sectors)
    else:
        y = _axis(y)
        ny = len(y) - 1
    nx = len(x) - 1
    if z is not None:
        z = _axis(z)
    nz = 0 if z is None else len(z) - 1
    if transition is not None and (isinstance(transition, bool) or not isinstance(transition, Integral) or not 0 <= transition < nz):
        raise ValueError("Expected an axial transition interval.")
    cut = nz if transition is None else int(transition)
    count = nx * ny * (1 if not nz else nz if cut == nz else cut + 7 + 2 * (nz - cut - 1))
    if isinstance(max_cells, bool) or not isinstance(max_cells, Integral) or not 0 < count <= min(max_cells, 2**31 // 64):
        raise ValueError(f"Requested {count} cells exceed the budget or sparse index range.")
    if ring:
        t = np.arange(ny) * (2 * np.pi / ny)
        xy = np.column_stack(((np.cos(t)[:, None] * x).ravel(), (np.sin(t)[:, None] * x).ravel()))
    else:
        xy = np.column_stack((np.tile(x, len(y)), np.repeat(y, len(x))))
    size = len(xy)
    a = np.arange(size).reshape(-1, nx + 1)[:ny, :-1].ravel()
    b = (a + nx + 1) % size
    q = np.column_stack((a, a + 1, b + 1, b))
    ids = np.arange(size)
    if not nz:
        return HybridMesh(xy, (Block("quad", q, np.zeros(len(q), dtype=int)),), ids[:: nx + 1], ids[nx :: nx + 1])
    points = np.column_stack((np.tile(xy, (nz + 1, 1)), np.repeat(z, size)))
    blocks = []

    def stack(kind, base, first, last):
        if last > first:
            k = np.repeat(np.arange(first, last), len(base))
            blocks.append(Block(kind, np.tile(base, (last - first, 1)) + size * k[:, None], k))

    stack("hex", np.column_stack((q, q + size)), 0, cut)
    if cut < nz:
        # The lower and four lateral faces stay quadrilateral. The upper
        # diagonal matches the two wedges in every subsequent interval.
        lower = q + cut * size
        upper = lower + size
        centers = points[lower].mean(axis=1)
        centers[:, 2] = z[cut] + (z[cut + 1] - z[cut]) / 2
        apex = np.arange(len(points), len(points) + len(q))
        points = np.vstack((points, centers))
        bases = [lower]
        for i in range(4):
            j = (i + 1) % 4
            bases.append(np.column_stack((lower[:, i], upper[:, i], upper[:, j], lower[:, j])))
        pyramids = np.column_stack((np.vstack(bases), np.tile(apex, 5)))
        blocks.append(Block("pyramid", pyramids, np.full(len(pyramids), cut)))
        tri = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
        tets = np.column_stack((tri[:, [0, 2, 1]] + (cut + 1) * size, np.tile(apex, 2)))
        blocks.append(Block("tet", tets, np.full(len(tets), cut)))
        stack("prism", np.column_stack((tri, tri + size)), cut + 1, nz)
    return HybridMesh(points, tuple(blocks), ids, ids + nz * size)


def _rule(kind):
    # All reference coordinates lie in [0,1]. For pyramids use the
    # collapsed cube map, with its Jacobian included at integration.
    if kind == "tet":
        yield np.full(4, 0.25), np.vstack((-np.ones(3), np.eye(3))), 1 / 6
        return
    g = (0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3))
    if kind == "prism":
        for u, v in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)):
            yield from _sweep_rule(kind, np.array([1 - u - v, u, v]), np.array([[-1, -1], [1, 0], [0, 1]]), 1 / 6, g)
        return
    for u, v in product(g, repeat=2):
        N = np.array([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v])
        D = np.array([[v - 1, u - 1], [1 - v, -u], [v, u], [-v, 1 - u]])
        if kind == "quad":
            yield N, D, 0.25
        elif kind in ("pyramid", "hex"):
            yield from _sweep_rule(kind, N, D, 0.25, g)
        else:
            raise ValueError("Unsupported cell family.")


def _sweep_rule(kind, N, D, weight, g):
    for w in g:
        bottom = np.column_stack(((1 - w) * D, -N))
        if kind == "pyramid":
            yield np.r_[(1 - w) * N, w], np.vstack((bottom, [0, 0, 1])), weight / 2
        else:
            yield np.r_[(1 - w) * N, w * N], np.vstack((bottom, np.column_stack((w * D, N)))), weight / 2


def _coefficient(data, count, positive):
    a = np.asarray(data)
    if a.dtype.kind not in "iuf" or a.shape not in ((), (count,)) or not np.isfinite(a).all() or positive and np.any(a <= 0):
        raise ValueError("Expected finite scalar or per-cell inputs with positive conductivity.")
    return np.broadcast_to(a.astype(float), (count,))


def assemble_diffusion(*, mesh, conductivity=1.0, source=0.0):
    """Assemble scalar stiffness, integrated load and cell measures on mapped_mesh output."""
    k = _coefficient(conductivity, mesh.cell_count, True)
    f = _coefficient(source, mesh.cell_count, False)
    rhs = np.zeros(len(mesh.points))
    volumes = np.zeros(mesh.cell_count)
    rows, cols, data = [], [], []
    offset = 0
    for block in mesh.blocks:
        for i in range(0, len(block.cells), 2048):
            cells = block.cells[i : i + 2048]
            sl = slice(offset, offset + len(cells))
            x = mesh.points[cells]
            x -= x[:, :1].copy()
            A = np.zeros((*cells.shape, cells.shape[1]))
            for N, D, weight in _rule(block.kind):
                J = D.T @ x
                det = np.linalg.det(J)
                if not np.isfinite(det).all() or np.any(det <= 64 * np.finfo(float).eps * np.max(abs(J), axis=(1, 2)) ** J.shape[1]):
                    raise ValueError(f"Inverted or numerically unresolved {block.kind} cell.")
                grad = np.linalg.solve(J, D.T[None])
                dv = weight * det
                A += (grad.transpose(0, 2, 1) @ grad) * (k[sl] * dv)[:, None, None]
                np.add.at(rhs, cells, (f[sl] * dv)[:, None] * N)
                volumes[sl] += dv
            rows.append(np.broadcast_to(cells[:, :, None], A.shape).ravel())
            cols.append(np.broadcast_to(cells[:, None, :], A.shape).ravel())
            data.append(A.ravel())
            offset += len(cells)
    return SparseMatrix.from_coo(size=len(rhs), rows=np.concatenate(rows), columns=np.concatenate(cols), values=np.concatenate(data)), rhs, volumes


def solve_diffusion(*, mesh, conductivity=1.0, source=0.0, start=0.0, end=1.0, backend="cpu", precision="float64", rtol=1e-10):
    """Prescribe the two end potentials and insulate the remaining walls."""
    matrix, load, _ = assemble_diffusion(mesh=mesh, conductivity=conductivity, source=source)
    ids = np.concatenate((mesh.start, mesh.end))
    values = np.repeat([start, end], [len(mesh.start), len(mesh.end)])
    return ConstrainedSystem(matrix=matrix, dofs=ids, values=values, method="cg", preconditioner="jacobi", backend=backend, precision=precision, rtol=rtol).solve(rhs=load)
