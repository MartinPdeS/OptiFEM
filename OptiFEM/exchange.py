"""Linear mesh and tabular data exchange. No native MPH or executable imports."""

# Mesh parser adapted from OptiFEM-Benchmarks (MIT, Martin Poinsinet de Sivry-Houle).
import math
from pathlib import Path
import numpy as np
from .space import FunctionSpace
from .coupling import _locate


def read_mphtxt(*, data: bytes, scale: float) -> tuple:
    """Parse one Mesh v4 object, preserving element winding and domain identifiers."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Provide a finite positive scale in metres per coordinate unit")
    rows = (line.partition("#")[0].split() for line in data.decode("utf-8-sig").splitlines())
    rows = (row for row in rows if row)

    def record(width, description):
        row = next(rows, None)
        if row is None or len(row) != width:
            raise ValueError(f"Expected {width} fields for {description}, got {row}")
        return row

    def integer(name):
        return int(record(1, name)[0])

    def name():
        count, text = record(2, "length-prefixed name")
        if int(count) != len(text):
            raise ValueError(f"Invalid string length for {text}")
        return text

    if record(2, "format") != ["0", "1"] or integer("tag count") != 1:
        raise ValueError("Expected a single MPHTXT 0 1 mesh")
    name()
    if integer("type count") != 1 or name() != "obj" or record(3, "object") != ["0", "0", "1"]:
        raise ValueError("Expected a single mesh object")
    if name() != "Mesh" or integer("version") != 4:
        raise ValueError("Only MPHTXT Mesh version 4 is supported")
    dim = integer("space dimension")
    count = integer("vertex count")
    base = integer("lowest vertex index")
    if dim not in (2, 3) or count < dim + 1 or base < 0:
        raise ValueError("Invalid dimension, point count or vertex base")
    points = np.array([record(dim, "vertex") for _ in range(count)], dtype=float) * scale
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite mesh coordinates")
    blocks = {}
    kind = "tri" if dim == 2 else "tet"
    for _ in range(integer("element type count")):
        tag = name()
        width = integer("vertices per element")
        size = integer("element count")
        if tag in blocks or tag not in ("vtx", "edg", "tri", "tet") or width != {"vtx": 1, "edg": 2, "tri": 3, "tet": 4}[tag] or width > dim + 1 or size < 0:
            raise ValueError(f"Unsupported or repeated block {tag}. Export linear simplices only.")
        indices = np.array([record(width, tag) for _ in range(size)], dtype=np.int64)
        if size and (indices.min() < base or indices.max() >= base + count):
            raise ValueError(f"Out-of-range vertex in {tag}")
        entities = integer("geometric entity count")
        if entities not in (0, size):
            raise ValueError(f"Inconsistent geometric entity count for {tag}")
        labels = [integer("geometric entity index") for _ in range(entities)]
        blocks[tag] = (indices - base, labels)
    if next(rows, None) is not None:
        raise ValueError("Unexpected trailing data after mesh")
    if kind not in blocks or not len(blocks[kind][0]):
        raise ValueError(f"Missing domain elements ({kind})")
    cells, labels = blocks[kind]
    from .mesh_checks import validate_mesh

    validate_mesh(points=points, cells=cells)
    mesh = FunctionSpace(points=points, cells=cells)
    tag = "edg" if dim == 2 else "tri"
    boundaries = {}
    if tag in blocks:
        facets, ids = blocks[tag]
        if ids:
            ids = np.asarray(ids)
            boundaries = {int(i): facets[ids == i] for i in np.unique(ids)}
    return mesh, np.asarray(labels, dtype=int), boundaries


def compare(*, space, values, reference, coordinate_scale=1.0, value_scale=1.0, column=None, location="node", rtol=1e-5, atol=0.0) -> dict:
    """Sample the original simplex mesh at reference rows [x,y,(z),value].

    CSV comments begin with %. Select the zero-based data column explicitly
    when exporting multiple solutions. Coordinates are scaled to metres.
    """
    if not np.isfinite([coordinate_scale, value_scale, rtol, atol]).all() or coordinate_scale <= 0 or value_scale == 0 or min(rtol, atol) < 0:
        raise ValueError("Check scales and tolerances")
    data = np.loadtxt(reference, comments="%", delimiter=",", ndmin=2) if isinstance(reference, (str, Path)) else np.asarray(reference)
    d = space.points.shape[1]
    if data.ndim != 2 or len(data) == 0 or not np.isfinite(data).all() or space.cells.shape[1] != d + 1 or location not in ("node", "cell"):
        raise ValueError("Expected finite reference rows and a linear simplex mesh")
    if column is None:
        if data.shape[1] != d + 1:
            raise ValueError("Select exactly one reference field column")
        column = d
    if type(column) != int or not d <= column < data.shape[1]:
        raise ValueError("Invalid reference column")
    coordinates = data[:, :d] * coordinate_scale
    if np.iscomplexobj(coordinates) and coordinates.imag.any():
        raise ValueError("Coordinates must be real")
    target = data[:, column] * value_scale
    a = np.asarray(values)
    if a.shape != (len(space.points if location == "node" else space.cells),) or not np.isfinite(a).all():
        raise ValueError("Expected finite scalar samples on the given mesh")
    cells, weights = _locate(source=space, points=coordinates.real)
    sampled = np.einsum("ij,ij->i", weights, a[space.cells[cells]]) if location == "node" else a[cells]
    errors = sampled - target
    scale = np.linalg.norm(target)
    return dict(
        samples=len(target),
        passed=bool(np.all(abs(errors) <= atol + rtol * abs(target))),
        maximum=float(abs(errors).max()),
        rms=float(np.linalg.norm(errors) / math.sqrt(len(errors))),
        relativeL2=float(np.linalg.norm(errors) / scale) if scale else None,
        coordinates=coordinates.real,
        difference=errors,
    )


def read_parameters(*, text: str) -> dict:
    """Read ordered COMSOL parameter lines: name, arithmetic expression, optional [unit].

    Unit conversion uses a restricted SI vocabulary. Arithmetic references
    must use the same units for addition. No calls, macros or evaluation of Python.
    """
    import ast
    import re
    import pint

    registry = pint.UnitRegistry()
    values = {}
    for line in text.splitlines():
        line = line.partition("%")[0].strip()
        if not line:
            continue
        key, expr = line.split(maxsplit=1)
        if not key.isidentifier() or key in values or len(expr) > 512:
            raise ValueError("Invalid or duplicate parameter")
        expr = re.sub(r"(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?)\[([a-zA-Zµ]+)\]", r"(\1*\2)", expr)
        try:
            root = ast.parse(expr.replace("^", "**"), mode="eval").body
        except SyntaxError as exc:
            raise ValueError("Unsupported parameter syntax") from exc

        def quantity(node):
            if isinstance(node, ast.Constant) and type(node.value) in (float, int):
                return registry.Quantity(float(node.value))
            if isinstance(node, ast.Name):
                if node.id in values:
                    return values[node.id]
                if node.id in {"m", "cm", "mm", "um", "µm", "nm", "s", "ms", "K", "A", "V", "W", "Pa", "Hz", "GHz", "THz", "kg", "J", "S"}:
                    return registry.Quantity(1, node.id)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
                return -quantity(node.operand)
            if isinstance(node, ast.BinOp):
                a, b = quantity(node.left), quantity(node.right)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.Div):
                    return a / b
                if isinstance(node.op, ast.Pow) and b.dimensionless and abs(float(b)) <= 12 and float(b).is_integer():
                    return a ** int(float(b))
            raise ValueError("Unsupported parameter expression")

        value = quantity(root).to_base_units()
        if not math.isfinite(value.magnitude):
            raise ValueError("Nonfinite parameter")
        values[key] = value
    return values
