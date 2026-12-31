"""Full-vector leakage studies on a nested antiresonant fiber."""

import numpy as np
from .cad import CAD
from .space import FunctionSpace
from .maxwell import solve_vector_modes
from .core.arrays import _magnitude, _real


def nested_fiber_mesh(*, core_radius: float = 27.5e-6, tube_radius: float = 22e-6, nested_radius: float = 11e-6, wall: float = 0.6e-6, spacing: float = 2e-6, wall_layers: int = 1, pml_thickness: float = 6e-6) -> tuple[FunctionSpace, np.ndarray, np.ndarray]:
    """Mesh one quadrant of a six-tube nested hollow fiber using OptiFEM[cad].

    All dimensions are in metres. Both tube walls have the same thickness.
    Each tube joins its parent with half a wall thickness of overlap.
    The silica jacket extends four wall thicknesses before the Cartesian
    PML. Return curved triangles and Boolean glass and core cell masks.
    Use electric and magnetic mirrors at the two lower coordinate limits.
    """
    r, a, b, w, h, p = [float(_real(values=_magnitude(x, "m"), name="length").item()) * 1e6 for x in (core_radius, tube_radius, nested_radius, wall, spacing, pml_thickness)]
    if not (r > a > b + 2 * w and b > w > 0 and h > 0 and p > 0 and type(wall_layers) is int and wall_layers >= 1):
        raise ValueError("Check six-tube clearance, wall thickness and mesh dimensions")
    jacket = r + 2 * a - w / 2
    side = jacket + 4 * w + p
    with CAD() as cad:
        occ = cad.occ
        box = occ.addRectangle(0, 0, 0, side, side)
        circles = [(0, 0, jacket)]
        for angle in (0, np.pi / 3):
            for d, radius in ((r + a, a), (r + 2 * a - b - w / 2, b)):
                x, y = d * np.array([np.cos(angle), np.sin(angle)])
                circles.extend([(x, y, radius), (x, y, radius - w)])
        disks = [(2, occ.addDisk(x, y, 0, t, t)) for x, y, t in circles]
        _, parts = occ.fragment([(2, box)], disks)
        domain, inside, *rings = map(set, parts)
        glass = domain - inside
        for outer, inner in zip(rings[::2], rings[1::2]):
            glass.update(domain & (outer - inner))
        occ.remove(list(set().union(*parts) - domain), recursive=True)
        air = domain - glass
        joined, _ = occ.fuse(sorted(glass)[:1], sorted(glass)[1:])
        _, groups = occ.fragment(joined, sorted(air))
        glass = set().union(*groups[: len(joined)])
        domain = set().union(*groups)
        occ.synchronize()
        mesh = cad.model.mesh
        cad.gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        cad.gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        # Size on both material interfaces, with gradual growth into air.
        edges = [tag for _, tag in cad.model.getEntities(1) if cad.model.getType(1, tag) == "Ellipse" or cad.model.getType(1, tag) == "Circle"]
        distance = mesh.field.add("Distance")
        mesh.field.setNumbers(distance, "CurvesList", edges)
        mesh.field.setNumber(distance, "Sampling", 1000)
        limit = mesh.field.add("Threshold")
        for key, value in dict(InField=distance, SizeMin=min(h, w / wall_layers), SizeMax=h, DistMin=w / 2, DistMax=3 * h).items():
            mesh.field.setNumber(limit, key, value)
        mesh.field.setAsBackgroundMesh(limit)
        mesh.generate(2)
        mesh.setOrder(2)
        nodes, xyz, _ = mesh.getNodes()
        mapping = np.empty(int(max(nodes)) + 1, dtype=int)
        mapping[nodes] = np.arange(len(nodes))
        points = xyz.reshape(-1, 3)[:, :2] * 1e-6
        blocks = []
        labels = []
        for entity in sorted(domain):
            _, ids = mesh.getElementsByType(9, entity[1])
            blocks.append(mapping[ids.reshape(-1, 6)])
            labels.extend([entity in glass] * len(blocks[-1]))
        cells = np.vstack(blocks)
    points[abs(points) < 1e-14] = 0
    space = FunctionSpace(points=points, cells=cells)
    core = np.linalg.norm(points[cells[:, :3]].mean(axis=1), axis=1) < r * 1e-6
    return space, np.array(labels), core


def qualify_nested_fiber(
    *,
    wavelength: float = 2e-6,
    glass_index: float = 1.44,
    core_radius: float = 27.5e-6,
    tube_radius: float = 22e-6,
    nested_radius: float = 11e-6,
    wall: float = 0.6e-6,
    spacing: float = 3e-6,
    pml_thickness: float = 6e-6,
    pml_strength: float = 2,
    order: int = 1,
    count: int = 3,
    relative_tolerance: float = 0.1,
) -> dict:
    """Screen numerical stability of confinement loss in a nested six-tube fiber.

    Lengths are in metres. Glass is real and homogeneous. The fundamental
    candidate must be isolated by core intensity in the x-polarized sector.
    Change mesh resolution twice, then vary PML width, strength and solver
    tolerance separately. Report signed dB/km. A pass establishes stability
    under these perturbations only, without experimental or absolute calibration.
    Requires the cad extra. Increase order and mode count for independent checks.
    """
    wavelength, core_radius, spacing, pml_thickness = [float(_real(values=_magnitude(x, "m"), name="length").item()) for x in (wavelength, core_radius, spacing, pml_thickness)]
    if not (0 < relative_tolerance < 1 and 1 < glass_index < np.inf and 0 < wavelength < core_radius and 0 < pml_strength < np.inf and type(count) is int and count >= 2):
        raise ValueError("Check wavelength, glass, PML, candidate count and tolerance")
    target = np.sqrt(1 - (2.4048255577 * wavelength / (2 * np.pi * core_radius)) ** 2)
    rows = []
    previous = None
    for case, scale, layers, width, strength, tolerance in (("coarse", 1, 1, 1, 1, 1e-9), ("medium", 0.75, 1, 1, 1, 1e-9), ("fine", 0.5, 2, 1, 1, 1e-9), ("strength", 0.5, 2, 1, 1.5, 1e-9), ("solver", 0.5, 2, 1, 1, 1e-11), ("width", 0.5, 2, 0.75, 1, 1e-9)):
        dimensions = (scale, layers)
        if dimensions != previous:
            space, glass, core = nested_fiber_mesh(core_radius=core_radius, tube_radius=tube_radius, nested_radius=nested_radius, wall=wall, spacing=spacing * scale, wall_layers=layers, pml_thickness=pml_thickness)
            previous = dimensions
        modes = solve_vector_modes(
            space=space, wavelength=wavelength, refractive_index=np.where(glass, glass_index, 1.0), target_index=target, count=count, order=order, symmetry_x="electric", symmetry_y="magnetic", pml_strength=strength * pml_strength, pml_thickness=pml_thickness * width, rtol=tolerance
        )
        fractions = modes.confinement_factor(region=core)
        runner, best = np.argsort(fractions)[-2:]
        index = modes.effective_indices[best]
        rows.append(
            dict(
                case=case,
                cells=len(glass),
                spacing_m=spacing * scale,
                wall_layers=layers,
                pml_m=pml_thickness * width,
                strength=strength * pml_strength,
                rtol=tolerance,
                core_fraction=float(fractions[best]),
                separation=float(fractions[best] - fractions[runner]),
                real_index=float(index.real),
                imag_index=float(index.imag),
                residual=float(modes.residuals[best]),
                loss_db_per_km=float(modes.loss_db_per_m[best] * 1000),
            )
        )
        del modes
    baseline = rows[2]
    reasons = []
    for i, row in enumerate(rows):
        if row["core_fraction"] < 0.8 or row["separation"] < 0.1 or abs(row["real_index"] - target) > 0.5 * (1 - target):
            reasons.append(row["case"] + " ambiguous core mode")
        if not (0 < row["loss_db_per_km"] < np.inf and row["imag_index"] > 10 * max(row["residual"], np.finfo(float).eps)):
            reasons.append(row["case"] + " unresolved attenuation")
        reference = rows[1] if i == 0 else baseline
        delta = abs(row["loss_db_per_km"] - reference["loss_db_per_km"])
        row["relative_change"] = delta / max(abs(reference["loss_db_per_km"]), np.finfo(float).tiny)
        if not row["relative_change"] <= relative_tolerance:
            reasons.append(row["case"] + " loss drift")
    return dict(passed=not reasons, reasons=reasons, runs=rows, relative_tolerance=relative_tolerance)
