"""Conforming quadratic scalar diffusion for unmodified mapped_mesh output."""

from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from numbers import Integral, Real

import numpy as np

from .hybrid import Block, _coefficient
from .mixed import ConstrainedSystem
from .space import SparseMatrix


@dataclass(frozen=True)
class QuadraticSystem:
    """Nodal mesh, cell measures and assembled operators in block order."""

    points: np.ndarray
    blocks: tuple[Block, ...]
    start: np.ndarray
    end: np.ndarray
    matrix: SparseMatrix
    load: np.ndarray
    measures: np.ndarray


@dataclass(frozen=True)
class QuadraticSolution:
    """Residuals at the enriched end sets include all boundary reactions."""

    points: np.ndarray
    blocks: tuple[Block, ...]
    start: np.ndarray
    end: np.ndarray
    values: np.ndarray
    residual: np.ndarray
    relative_residual: float


_QUAD = ((0, 0), (1, 0), (1, 1), (0, 1))
_TRI = ((0, 0), (1, 0), (0, 1))


@cache
def _element(kind):
    # A tuple of corners identifies each global interpolation node, even
    # when adjacent elements traverse the same edge in opposite directions.
    if kind == "tet":
        vertices = np.vstack((np.zeros(3), np.eye(3)))
        supports = [(i,) for i in range(4)] + list(combinations(range(4), 2))
    elif kind in ("quad", "pyramid", "hex", "prism"):
        base = _TRI if kind == "prism" else _QUAD
        n = len(base)
        ring = [(i,) for i in range(n)] + [(i, (i + 1) % n) for i in range(n)]
        if n == 4:
            ring.append(tuple(range(4)))
        if kind == "quad":
            vertices = np.asarray(base)
            supports = ring
        elif kind == "pyramid":
            vertices = np.array([(*v, 0) for v in base] + [(0, 0, 1)])
            supports = ring[:4] + [(4,)] + ring[4:8] + [(i, 4) for i in range(4)] + [ring[-1]]
        else:
            vertices = np.array([(*v, z) for z in range(2) for v in base])
            top = [tuple(i + n for i in row) for row in ring]
            supports = ring[:n] + top[:n] + ring[n:] + top[n:] + [a + b for a, b in zip(ring, top)]
    else:
        raise ValueError(f"Unsupported quadratic cell family {kind}.")
    nodes = np.array([vertices[list(row)].mean(axis=0) for row in supports])
    if kind == "pyramid":
        # Cube axes collapse toward the apex. A side edge midpoint keeps
        # its base corner's (u, v) at half height.
        nodes[nodes[:, 2] == 0.5, :2] *= 2

    # Q2 on square faces, P2 on triangles. For pyramids use the rational
    # span u^i v^j (1-w)^max(i,j) w^k with max(i,j)+k <= 2.
    dim = vertices.shape[1]
    exponents = []
    for powers in product(range(3), repeat=dim):
        if kind in ("prism", "tet") and sum(powers[: 2 if kind == "prism" else 3]) > 2:
            continue
        collapse = max(powers[:2]) if kind == "pyramid" else 0
        if collapse + powers[-1] <= 2:
            exponents.append((*powers, collapse))
    powers = np.array(exponents)

    def evaluate(points):
        factors = np.column_stack((points, 1 - points[:, -1]))
        return np.prod(factors[:, None, :] ** powers, axis=2)

    inverse = np.linalg.inv(evaluate(nodes))
    roots, weights = np.polynomial.legendre.leggauss(4)
    rule = []
    for indices in product(range(4), repeat=dim):
        p = (roots[list(indices)] + 1) / 2
        weight = np.prod(weights[list(indices)] / 2)
        # Integrate simplices with a Duffy transform of tensor Gauss points.
        if kind in ("tet", "prism"):
            if kind == "tet":
                p[2] *= (1 - p[0]) * (1 - p[1])
                weight *= (1 - p[0]) * (1 - p[1])
            p[1] *= 1 - p[0]
            weight *= 1 - p[0]
        monomials = evaluate(p[None])[0]
        derivative = powers * monomials[:, None] / np.r_[p, 1 - p[-1]]
        derivative[:, dim - 1] -= derivative[:, dim]
        rule.append((monomials @ inverse, inverse.T @ derivative[:, :dim], weight))
    return len(vertices), supports, rule


def _enrich(mesh, max_dofs, max_entries):
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (max_dofs, max_entries)):
        raise ValueError("Use positive integer max_dofs and max_entries.")
    entries = sum(len(b.cells) * len(_element(b.kind)[1]) ** 2 for b in mesh.blocks)
    if entries > min(max_entries, 2**31 - 1) or len(mesh.points) > max_dofs:
        raise ValueError(f"Quadratic mesh needs {entries} sparse contributions. Check max_entries and max_dofs.")
    extra, blocks = {}, []
    size = len(mesh.points)
    for block in mesh.blocks:
        corners, supports, _ = _element(block.kind)
        cells = block.cells
        if cells.ndim != 2 or cells.shape[1] != corners or cells.dtype.kind not in "iu" or cells.min() < 0 or cells.max() >= size or np.any(np.diff(np.sort(cells, axis=1), axis=1) == 0):
            raise ValueError(f"Invalid {block.kind} corner indices.")
        expanded = np.empty((len(cells), len(supports)), dtype=np.int64)
        expanded[:, :corners] = cells
        for j, support in enumerate(supports[corners:], corners):
            for i, ids in enumerate(np.sort(cells[:, support], axis=1)):
                expanded[i, j] = extra.setdefault(tuple(ids), size + len(extra))
                if size + len(extra) > max_dofs:
                    raise ValueError(f"Quadratic mesh exceeds max_dofs={max_dofs}.")
        blocks.append(Block(block.kind, expanded, block.intervals))
    points = np.empty((size + len(extra), mesh.points.shape[1]))
    points[:size] = mesh.points
    start, end = set(mesh.start), set(mesh.end)
    for support, index in extra.items():
        points[index] = mesh.points[list(support)].mean(axis=0)
        if start.issuperset(support):
            start.add(index)
        if end.issuperset(support):
            end.add(index)
    return points, tuple(blocks), np.array(sorted(start)), np.array(sorted(end))


def assemble_quadratic(*, mesh, conductivity=1.0, source=0.0, max_dofs=250000, max_entries=12000000) -> QuadraticSystem:
    """Assemble isotropic steady diffusion with constant or per-cell data."""
    points, blocks, start, end = _enrich(mesh, max_dofs, max_entries)
    k = _coefficient(conductivity, mesh.cell_count, True)
    f = _coefficient(source, mesh.cell_count, False)
    load = np.zeros(len(points))
    measures = np.zeros(mesh.cell_count)
    rows, cols, data = [], [], []
    offset = 0
    for block in blocks:
        _, _, rule = _element(block.kind)
        for begin in range(0, len(block.cells), 512):
            cells = block.cells[begin : begin + 512]
            sl = slice(offset, offset + len(cells))
            coords = points[cells] - points[cells[:, :1]]
            local = np.zeros((*cells.shape, cells.shape[1]))
            rhs = np.zeros(cells.shape)
            for basis, gradient, weight in rule:
                jacobian = gradient.T @ coords
                determinant = np.linalg.det(jacobian)
                bound = 256 * np.finfo(float).eps * np.max(abs(jacobian), axis=(1, 2)) ** points.shape[1]
                if not np.all(np.isfinite(determinant) & (determinant > bound)):
                    raise ValueError(f"Inverted or numerically unresolved {block.kind} geometry.")
                physical = np.linalg.solve(jacobian, gradient.T[None])
                dv = determinant * weight
                local += (physical.transpose(0, 2, 1) @ physical) * (dv * k[sl])[:, None, None]
                rhs += (dv * f[sl])[:, None] * basis
                measures[sl] += dv
            np.add.at(load, cells, rhs)
            rows.append(np.broadcast_to(cells[:, :, None], local.shape).ravel())
            cols.append(np.broadcast_to(cells[:, None, :], local.shape).ravel())
            data.append(local.ravel())
            offset += len(cells)
    if not np.all(np.isfinite(load)) or not np.all(np.isfinite(measures) & (measures > 0)):
        raise ValueError("Nonfinite quadratic load or unresolved cell measure.")
    matrix = SparseMatrix.from_coo(size=len(points), rows=np.concatenate(rows), columns=np.concatenate(cols), values=np.concatenate(data))
    return QuadraticSystem(points, blocks, start, end, matrix, load, measures)


def solve_quadratic(*, mesh, conductivity=1.0, source=0.0, start=0.0, end=1.0, rtol=1e-11, max_dofs=250000, max_entries=12000000) -> QuadraticSolution:
    """Prescribe both enriched ends and insulate the remaining walls."""
    if any(isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) for x in (start, end, rtol)) or not 0 < rtol < 1:
        raise ValueError("Use finite end values and a relative solver tolerance in (0,1).")
    system = assemble_quadratic(mesh=mesh, conductivity=conductivity, source=source, max_dofs=max_dofs, max_entries=max_entries)
    ids = np.concatenate((system.start, system.end))
    values = np.repeat([start, end], [len(system.start), len(system.end)])
    solver = ConstrainedSystem(matrix=system.matrix, dofs=ids, values=values, method="cg", preconditioner="jacobi", backend="cpu", rtol=rtol)
    result = solver.solve(rhs=system.load)
    return QuadraticSolution(system.points, system.blocks, system.start, system.end, result.values, result.residual, float(result.relative_residual[0]))
