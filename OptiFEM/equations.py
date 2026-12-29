"""Dimension-checked reaction expressions for scalar P1 evolution."""

import ast
import numpy as np
from .core.arrays import _magnitude
from .evolution import PDEProblem
from .space import SparseMatrix


def reaction_diffusion(*, mesh, diffusivity, reaction, rates=None, fields=None, dofs=(), values=0, **options) -> PDEProblem:
    """Assemble du/dt = div(D grad u) + R using a lumped reaction and exact tangent.

    Parameters
    ----------
    mesh : FunctionSpace
        Linear simplex mesh, coordinates in metres.
    diffusivity : float or array
        Positive diffusivity in m²/s per cell or constant.
    reaction : str
        Arithmetic expression in dimensionless u, time t (s), coordinate
        variables x,y,z (m), rates and dimensionless nodal fields. Result in 1/s.
    rates : dict, optional
        Named finite scalar coefficients in inverse seconds.
    fields : dict, optional
        Prescribed dimensionless arrays of shape (nodes,) in mesh ordering.
    dofs, values, options
        Dirichlet indices, values and remaining PDEProblem options.

    Returns
    -------
    PDEProblem
        Natural zero flux elsewhere. Fixed fields are copied at assembly.
    """
    diffusivity = _magnitude(diffusivity, "m**2/s")
    if mesh.order != 1 or not np.isfinite(diffusivity).all() or np.any(np.asarray(diffusivity) <= 0):
        raise ValueError("Use linear elements and positive diffusivity.")
    return reaction_system(mesh=mesh, operator=mesh.stiffness(coefficient=diffusivity), mass=mesh.mass(), reactions={"u": reaction}, rates=rates, fields=fields, dofs=dofs, values=values, **options)


def _compile(*, mesh, reaction, unknowns, rates, fields):
    """Compile one expression to nodal values and directional derivatives."""
    if not isinstance(reaction, str) or len(reaction) > 200:
        raise ValueError("Enter up to 200 characters.")
    try:
        tree = ast.parse(reaction.strip(), mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Invalid reaction expression.") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Simplify the reaction.")
    count = len(mesh.points)
    dimensionless = (0, 0)
    units = {**dict.fromkeys(unknowns, dimensionless), "t": (0, 1)}
    data = dict(zip("xyz", mesh.points.T, strict=False))
    units.update({key: (1, 0) for key in data})
    for mapping, shape, unit in [(rates or {}, (), (0, -1)), (fields or {}, (count,), dimensionless)]:
        for name, value in mapping.items():
            array = np.asarray(_magnitude(value, "1/s" if unit == (0, -1) else "dimensionless"))
            if not isinstance(name, str) or not name.isidentifier() or name in units or array.shape != shape or array.dtype.kind not in "iuf" or not np.isfinite(array).all():
                raise ValueError("Check coefficient names, shapes and values.")
            units[name] = unit
            data[name] = array.astype(float)

    def evaluate(node, state, active):
        """Return value, derivative with respect to the active unknown and length/time powers."""
        if isinstance(node, ast.Name) and node.id in units:
            return state[node.id], float(node.id == active), units[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (float, int) and abs(node.value) <= 1e100:
            return np.float64(node.value), 0.0, dimensionless
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            a, da, unit = evaluate(node.operand, state, active)
            return -a, -da, unit
        if isinstance(node, ast.BinOp):
            a, da, left = evaluate(node.left, state, active)
            b, db, right = evaluate(node.right, state, active)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                if left != right:
                    raise ValueError("Only add terms with matching dimensions.")
                sign = 1 if isinstance(node.op, ast.Add) else -1
                return a + sign * b, da + sign * db, left
            if isinstance(node.op, ast.Mult):
                return a * b, da * b + a * db, tuple(i + j for i, j in zip(left, right))
            if isinstance(node.op, ast.Div):
                return a / b, (da - db * (a / b)) / b, tuple(i - j for i, j in zip(left, right))
            if isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant) and type(node.right.value) is int and 1 <= b <= 8:
                return a**b, b * a ** (b - 1) * da, tuple(i * int(b) for i in left)
        raise ValueError("Use known names, numbers, arithmetic and powers 1 through 8.")

    with np.errstate(all="ignore"):
        _, _, unit = evaluate(tree.body, dict(data, **dict.fromkeys(unknowns, np.float64(0.5)), t=np.float64(1)), None)
    if unit != (0, -1):
        raise ValueError("Reaction must have units of inverse seconds.")

    def terms(*, state, time, active=None):
        """Evaluate at physical time, rejecting singular coefficients."""
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                value, slope, _ = evaluate(tree.body, dict(data, **state, t=np.float64(time)), active)
                return value if active is None else slope
        except ArithmeticError as exc:
            raise ValueError("Reaction is singular or overflows.") from exc

    return terms


def reaction_system(*, mesh, operator, reactions, rates=None, fields=None, **options) -> PDEProblem:
    """Add dimensionally checked nodal sources to a scalar block operator.

    Parameters
    ----------
    mesh : FunctionSpace
        Shared linear triangle or tetrahedron mesh in metres.
    operator : SparseMatrix
        Linear weak operator for dimensionless fields ordered by field, then node.
    reactions : dict
        Field names in operator order mapped to arithmetic expressions in
        inverse seconds. Each expression can use every unknown.
    rates, fields
        Scalar inverse seconds and prescribed dimensionless nodal data.
    **options
        Remaining PDEProblem arguments including load, mass and constraints.

    Returns
    -------
    PDEProblem
        Coupled problem using lumped reactions and a sparse Newton Jacobian.
    """
    names = list(reactions)
    count = len(mesh.points)
    size = len(names) * count
    if not names or mesh.order != 1 or operator.shape != (size, size) or any(not isinstance(key, str) or not key.isidentifier() or key in ("x", "y", "z", "t") for key in names):
        raise ValueError("Check linear mesh, block ordering and field identifiers.")
    compiled = [_compile(mesh=mesh, reaction=reactions[key], unknowns=names, rates=rates, fields=fields) for key in names]
    weights = mesh.integral_weights()
    nodes = np.arange(count)

    def residual(*, values, time):
        state = dict(zip(names, values.reshape(-1, count)))
        return np.concatenate([-weights * terms(state=state, time=time) for terms in compiled])

    def tangent(*, values, time):
        state = dict(zip(names, values.reshape(-1, count)))
        rows, cols, data = [], [], []
        for i, terms in enumerate(compiled):
            for j, name in enumerate(names):
                derivative = -weights * terms(state=state, time=time, active=name)
                if i == j or np.any(derivative):
                    rows.append(nodes + i * count)
                    cols.append(nodes + j * count)
                    data.append(derivative)
        return SparseMatrix.from_coo(size=size, rows=np.concatenate(rows), columns=np.concatenate(cols), values=np.concatenate(data))

    return PDEProblem(operator=operator, nonlinear=residual, jacobian=tangent, **options)
