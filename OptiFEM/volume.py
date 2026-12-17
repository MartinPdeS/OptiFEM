"""Boundary-fitted tetrahedral studies for the three-dimensional Studio editor."""

from hashlib import sha256
from math import prod
from time import perf_counter
import numpy as np
from .builder import _number
from .scattering import _scattering_dofs, solve_scattering_3d
from ._resources import ScatteringBudget
from .fullwave import solve_maxwell_3d
from . import _native
from .space import FunctionSpace
from .multiphysics import CurrentSolver, ElectrostaticSolver, ThermalSolver


def _triple(*, values, low=-1e4, high=1e4):
    """Validate three Cartesian entries with inclusive bounds."""
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError("Expected three Cartesian entries.")
    return np.array([_number(value=v, low=low, high=high) for v in values], dtype=float)


def calculate_volume(*, project, solve, progress=None):
    """Build a bounded Studio volume and optionally solve it.

    Parameters
    ----------
    project : dict
        Version 3 model. Coordinates and wavelength in µm. Source densities
        in W/m³ and boundary data in V or K.
    solve : bool
        Return fields in addition to the labeled mesh.
    progress : callable, optional
        Receives solver stages as keyword arguments.

    Returns
    -------
    dict
        Physical mesh, cell labels, nodal display fields and study metrics.
        Geometry uses µm in the editor and meters in the native mesh.
    """
    started = perf_counter()
    mode = project["physics"]
    if project["format"] != 3 or mode not in (
        "heat",
        "static",
        "current",
        "joule",
        "wave",
        "scattering",
    ):
        raise ValueError("Choose a supported 3D study.")
    size = _triple(values=project["size"], low=0.001)
    divisions = _triple(values=project["grid"], low=2, high=(2**31 - 1 if mode == "scattering" else 48))
    if np.any(divisions != divisions.astype(int)):
        raise ValueError("Use whole numbers of mesh intervals.")
    grid = divisions.astype(int)
    layers = project["pml"] if mode == "wave" else 0
    if type(layers) is not int or layers not in (0, *range(4, 17)):
        raise ValueError("Use zero or 4–16 PML layers.")
    scattering = mode == "scattering"
    order = project.get("order", 1) if scattering else 1
    if scattering:
        layers = project.get("shell", 2)
        if type(layers) is not int or not 2 <= layers <= 6 or type(order) is not int or order not in (1, 2):
            raise ValueError("Choose 2–6 layers and element order 1 or 2.")
    extended = grid.copy()
    if scattering:
        extended += 2 * layers
    else:
        extended[2] += layers
    bricks = prod(map(int, extended))
    if scattering:
        resources = ScatteringBudget.from_project(project=project, order=order)
        budget = resources.mesh_capacity
        if bricks * 6 > budget:
            raise ValueError(f"Mesh preview needs at least {bricks * 6:,} tetrahedra including PML. The {resources.limit:,} MiB RAM budget allows {budget:,}. Reduce intervals or raise the RAM share.")
    else:
        brick_limit = 2000 if mode == "wave" else 12000
        if bricks > brick_limit:
            raise ValueError(f"Reduce the mesh to {brick_limit:,} bricks including PML.")
        budget = 16000 if mode == "wave" else 100000
    solids = project["items"]
    if not isinstance(solids, list) or len(solids) > 24:
        raise ValueError("Use up to 24 solids.")
    if progress:
        progress(stage="Tetrahedral mesh")
    spacing = size / grid
    extent = size.copy()
    extent[2] += layers * spacing[2]
    if scattering:
        extent = extended * spacing
    sample = _native.Sample(extent * 1e-6, -(extent if scattering else size) * 0.5e-6)
    planes = [size[2] * 0.5e-6] if layers else []
    # Scale feature targets with the linear resolution relative to Studio's Normal grid.
    normal_count = 216 if scattering else 5 * 5 * 20 if mode == "wave" else 16 * 12 * 10
    local_scale = np.cbrt(normal_count / np.prod(grid))
    # Maxwell already resolves the longitudinal direction with many short intervals.
    base_target = max(spacing) * (1 if mode == "wave" else 0.8)
    targets = []
    caps = {}
    for i, s in enumerate(solids):
        name = str(i)
        center = _triple(values=s["center"])
        radii = _triple(values=s["size"], low=1e-6) / 2
        angle = np.deg2rad(_number(value=s.get("angle", 0), low=-360, high=360))
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
        extent_xy = abs(rotation) @ radii if s["kind"] in ("box", "extrusion") else radii
        if np.any(np.abs(center) + extent_xy > size / 2 + 1e-10):
            raise ValueError("Keep each solid inside the physical domain.")
        if scattering and np.any(np.abs(center) + extent_xy >= size / 2):
            raise ValueError("Leave background around the scatterer on all six sides.")
        lower = np.maximum(center - extent_xy, -size / 2)
        upper = np.minimum(center + extent_xy, size / 2)
        kind = s["kind"]
        requested = _number(value=s.get("meshSize", 0), low=0, high=1e4)
        target = 0
        if kind == "box" and abs(sine * cosine) > 1e-12:
            sample.add_solid(name, "box", center * 1e-6, radii * 1e-6, rotation)
            target = min(radii) / 2
        elif kind == "box":
            sample.add_box(name, lower * 1e-6, (upper - lower) * 1e-6)
        elif kind == "sphere" and radii[0] == radii[1] == radii[2]:
            sample.add_sphere(name, center * 1e-6, radii[0] * 1e-6)
            target = radii[0] / 3
        elif kind == "extrusion" or (kind == "cylinder" and radii[0] == radii[1]):
            polygon = []
            if kind == "extrusion":
                vertices = np.asarray(s["points"], dtype=float)
                if vertices.ndim != 2 or vertices.shape[1] != 2 or not 3 <= len(vertices) <= 32 or not np.all(abs(vertices) <= 0.5):
                    raise ValueError("Use 3–32 polygon vertices in the normalized footprint.")
                polygon = (center[:2] + (2 * vertices * radii[:2]) @ rotation[:2, :2].T) * 1e-6
            sample.add_footprint(name, lower * 1e-6, upper * 1e-6, polygon)
            caps[i] = (lower[2], upper[2])
            planes.extend(z * 1e-6 for z in caps[i] if abs(z) < size[2] / 2)
            target = min(radii[:2]) / (1 if mode == "wave" else 2)
        else:
            raise ValueError("Check primitive type and diameters.")
        if scattering and target:
            # Resolve the shorter local material wavelength as well as curvature.
            local_index = _number(value=s["mat"]["n"], low=1e-12, high=100) if s["op"] == "layer" else 1
            wavelength = _number(value=project["wavelength"], low=0.001, high=1e5)
            if order == 2:
                target *= 1.8
            base_target = min(max(spacing) * (0.9 if order == 2 else 0.5), wavelength / (local_index * (6 if order == 2 else 8)))
        target = requested or min(target * local_scale, base_target)
        targets.append(float(target))
        if target:
            sample.refine_region(name, target * 1e-6, 0)
    if scattering:
        # Force mesh planes at both ends of each physical axis.
        sample.add_box("physical", -size * 0.5e-6, size * 1e-6)
    try:
        native, memberships = sample.mesh_memberships(spacing * 1e-6, budget, planes)
    except OverflowError as error:
        if scattering:
            raise ValueError(f"Mesh preview exceeds {budget:,} tetrahedra under the {resources.limit:,} MiB RAM budget. Increase local spacing or raise the RAM share.") from error
        raise ValueError(f"Reduce mesh intervals or increase local spacing to stay within {budget:,} tetrahedra.") from error
    mesh = FunctionSpace._from_native(space=native)
    points = mesh.points * 1e6
    centers = points[mesh.cells].mean(axis=1)
    physical = np.all(abs(centers) < size / 2, axis=1) if scattering else centers[:, 2] < size[2] / 2
    labels = np.zeros(len(centers), dtype=int)
    media = [project["bg"]]
    groups = []
    bits = np.asarray(memberships)
    for i, s in enumerate(solids):
        mask = (bits & (1 << i)) != 0
        if i in caps:
            bottom, top = caps[i]
            mask &= (centers[:, 2] > bottom) & (centers[:, 2] < top)
        op = s["op"]
        if not mask.any():
            raise ValueError("A solid has no sampled cells. Increase the mesh density or enlarge it.")
        if op == "layer":
            groups.append(mask)
            media.append(s["mat"])
        elif groups and op in ("union", "subtract", "intersect"):
            if op == "union":
                groups[-1] |= mask
            elif op == "subtract":
                groups[-1] &= ~mask
            else:
                groups[-1] &= mask
        else:
            raise ValueError("Begin each Boolean group with a material layer.")
    for i, mask in enumerate(groups, 1):
        labels[mask] = i
    if any(not np.any(labels == i) for i in range(1, len(media))):
        raise ValueError("A region vanished after combining solids. Check overlaps and resolution.")

    def coefficient(*, key, low=1e-12, high=1e15):
        """Map one material property to tetrahedral order."""
        return np.array([_number(value=m[key], low=low, high=high) for m in media])[labels]

    if scattering or (solve and mode == "wave"):
        solver = project.get("linearSolver", "auto")
        index = coefficient(key="n", high=100)
        loss = coefficient(key="loss", low=0, high=50)
    if scattering:
        if project["bg"]["loss"] != 0:
            raise ValueError("Free-space scattering requires a lossless background.")
        active = (index + 1j * loss) ** 2 != project["bg"]["n"] ** 2
        numbering, unknowns = _scattering_dofs(points=mesh.points, cells=np.sort(mesh.cells, axis=1), active=active, order=order, local_order=True)
        del numbering
        estimate = resources.estimate(cells=len(labels), unknowns=unknowns, solver=solver)
        if solve and estimate["warning"]:
            raise ValueError(estimate["warning"])
    keep = np.zeros(len(points), dtype=bool)
    keep[mesh.cells[physical]] = True
    cells = np.cumsum(keep)[mesh.cells[physical]] - 1
    volumes = mesh.measures[physical] * 1e18
    quality = mesh.cell_quality[physical]
    vertices = points[mesh.cells[physical]]
    longest = np.maximum.reduce([np.linalg.norm(vertices[:, i] - vertices[:, j], axis=1) for i in range(4) for j in range(i)])
    # Twice the largest face area gives the shortest altitude via 3V/A.
    area = np.maximum.reduce([np.linalg.norm(np.cross(vertices[:, j] - vertices[:, i], vertices[:, k] - vertices[:, i]), axis=1) for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))])
    aspect = longest * area / (6 * volumes) * np.sqrt(2 / 3)
    fields = []
    metrics = []
    digest = sha256(mesh.points.tobytes())
    digest.update(mesh.cells.tobytes())
    digest.update(labels.tobytes())
    result = dict(
        meshId=digest.hexdigest(),
        localTargets=targets,
        ratios=quality.tolist(),
        points=points[keep].tolist(),
        cells=cells.tolist(),
        labels=labels[physical].tolist(),
        volumes=volumes.tolist(),
        quality=dict(minimum=float(quality.min()), median=float(np.median(quality)), aspect=float(aspect.max()), histogram=np.histogram(quality, bins=10, range=(0, 1))[0].tolist(), total=len(labels)),
        fields=fields,
        metrics=metrics,
    )
    if scattering:
        result["resources"] = estimate
    if not solve:
        return result

    def display(*, name, unit, values, vectors=None, nodal=False):
        """Project centroid samples onto the mesh nodes for visualization."""
        samples = np.asarray(values)
        if nodal:
            shown = samples[keep]
        else:
            samples = samples[physical]
            shown = np.bincount(cells.ravel(), weights=np.repeat(samples * volumes, 4)) / np.bincount(cells.ravel(), weights=np.repeat(volumes, 4))
        field = dict(name=name, unit=unit, values=shown.tolist())
        if not nodal:
            field["cellValues"] = samples.tolist()
        if vectors is not None:
            field["vectors"] = vectors[physical].tolist()
        fields.append(field)

    if scattering or mode == "wave":
        wavelength = _number(value=project["wavelength"], low=0.001, high=1e5)
        if scattering:
            azimuth, elevation, tilt = np.deg2rad(_triple(values=project.get("angles", [0, 0, 0])))
            horizontal = np.array([-np.sin(azimuth), np.cos(azimuth), 0])
            direction = np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])
            polarization = np.cos(tilt) * horizontal + np.sin(tilt) * np.cross(direction, horizontal)
            if progress:
                progress(stage="Plane wave · Maxwell solve and far field")
            solution = solve_scattering_3d(
                mesh=mesh,
                wavelength=wavelength * 1e-6,
                permittivity=(index + 1j * loss) ** 2,
                background_index=project["bg"]["n"],
                direction=direction,
                polarization=polarization,
                ellipticity=_number(value=project.get("ellipticity", 0), low=-45, high=45),
                pml_depth=layers * spacing * 1e-6,
                order=order,
                local_order=True,
                solver=solver,
                workers=4,
                reconstruct=order == 2,
                max_iterations=max(4800, min(12000, unknowns // 14)),
            )
            for label, vector in (("scattered", solution.scattered), ("total", solution.scattered + solution.incident), ("incident", solution.incident)):
                display(name=f"|E {label}|", unit="V/m", values=np.linalg.norm(vector, axis=1))
                display(name=f"Re E {label} · pol", unit="V/m", values=vector.real @ polarization, vectors=vector.real)
            result["linearSolve"] = dict(method=solution.solver, iterations=solution.iterations)
            # Recover a continuous field only within each material. Retain
            # independent traces at interfaces, including on shared edges.
            edge_a, edge_b = np.triu_indices(4, 1)
            endpoints = np.stack((np.column_stack((cells, cells[:, edge_a])), np.column_stack((cells, cells[:, edge_b]))), axis=-1)
            endpoints.sort(axis=-1)
            node_count = int(keep.sum())
            keys = (labels[physical, None] * node_count + endpoints[:, :, 0]) * node_count + endpoints[:, :, 1]
            unique, inverse = np.unique(keys.ravel(), return_inverse=True)
            inverse = inverse.ravel()
            physical_points = points[keep]
            left = (unique // node_count) % node_count
            right = unique % node_count
            sites = (physical_points[right] + physical_points[left]) / 2
            # Blend vertex-patch affine fits for the lowest-order field.
            # Edge-only averages have very few incident cells and can imprint
            # the tetrahedron orientation on an otherwise smooth solution.
            if order == 1:
                patches = inverse.reshape(-1, 10)[:, :4].ravel()
                offsets = np.repeat(centers[physical], 4, axis=0) - sites[patches]
                scale = np.linalg.norm(offsets, axis=1)
                weights = np.repeat(volumes, 4) / np.maximum(scale, 1e-30) ** 2
                design = np.column_stack((np.ones(len(offsets)), offsets))
                gram = np.zeros((len(unique), 4, 4))
                load = np.zeros((len(unique), 4, 3), complex)
                weighted = weights[:, None, None] * design[:, :, None]
                np.add.at(gram, patches, weighted * design[:, None, :])
                np.add.at(load, patches, weighted * np.repeat(solution.scattered[physical], 4, axis=0)[:, None, :])
                vertices_mask = left == right
                gram = gram[vertices_mask]
                # Dampen unresolved slopes on one-sided boundary patches.
                gram[:, 1:, 1:] += np.trace(gram[:, 1:, 1:], axis1=1, axis2=2)[:, None, None] * np.eye(3) * 0.02
                fits = np.linalg.solve(gram, load[vertices_mask])
                keys = unique[vertices_mask]
                label_offset = (unique // (node_count**2)) * (node_count**2)
                recovered = np.zeros((len(unique), 3), complex)
                for end in (left, right):
                    fit = fits[np.searchsorted(keys, label_offset + end * (node_count + 1))]
                    recovered += (fit[:, 0] + np.einsum("ni,nij->nj", sites - physical_points[end], fit[:, 1:])) / 2
            else:
                recovered = np.zeros((len(unique), 3), complex)
                np.add.at(recovered, inverse, (solution.samples[physical] * volumes[:, None, None]).reshape(-1, 3))
                recovered /= np.bincount(inverse, weights=np.repeat(volumes, 10))[:, None]
            chi = np.deg2rad(project.get("ellipticity", 0))
            phasor = np.cos(chi) * polarization + 1j * np.sin(chi) * np.cross(direction, polarization)
            incoming = np.exp(2j * np.pi * project["bg"]["n"] / wavelength * (sites @ direction))[:, None] * phasor
            result["sampleIds"] = inverse.tolist()
            for index_field, vector in ((0, recovered), (2, recovered + incoming)):
                fields[index_field]["quadratic"] = np.linalg.norm(vector, axis=1).tolist()
            radiation = solution.scattering + solution.absorption
            mismatch = abs(solution.extinction - radiation) / max(abs(solution.extinction), radiation, 1e-300)
            metrics.extend(
                [
                    ["Scattering (µm²)", solution.scattering * 1e12],
                    ["Absorption (µm²)", solution.absorption * 1e12],
                    ["Extinction (µm²)", solution.extinction * 1e12],
                    ["Energy mismatch (%)", 100 * mismatch],
                    ["Free unknowns", solution.unknowns],
                    ["Relative residual", solution.residual],
                    ["Min. steps / λ", float(wavelength / (max(index) * max(spacing)))],
                ]
            )
            result["resources"]["elapsedSeconds"] = perf_counter() - started
            result["farField"] = np.column_stack((solution.directions, np.sum(abs(solution.amplitude) ** 2, axis=1) * 1e12, solution.weights)).tolist()
            return result
        if loss[labels == 0].any() or np.any(labels[(abs(centers[:, 2]) > size[2] / 2 - spacing[2])]):
            raise ValueError("Leave a full lossless background cell at each z port.")
        if progress:
            progress(stage="3D Maxwell · edge assembly and sparse solve")
        port = project["bg"]["n"]
        wave = solve_maxwell_3d(
            mesh=mesh,
            wavelength=wavelength * 1e-6,
            permittivity=(index + 1j * loss) ** 2,
            port_index=port,
            solver=solver,
            workers=4,
            pml_depth=layers * spacing[2] * 1e-6,
        )
        result["linearSolve"] = dict(method=wave.solver, iterations=wave.iterations)
        for symbol, unit, vector in [
            ("E", "V/m", wave.electric),
            ("H", "A/m", wave.magnetic),
        ]:
            display(name=f"|{symbol}|", unit=unit, values=np.linalg.norm(vector, axis=1))
            for axis, component in zip("xyz", vector.T):
                display(name=f"Re {symbol}{axis}", unit=unit, values=component.real)
                display(name=f"Im {symbol}{axis}", unit=unit, values=component.imag)
        power = 0.5 * np.cross(wave.electric, wave.magnetic.conj()).real
        display(
            name="Power flow",
            unit="W/m²",
            values=np.linalg.norm(power, axis=1),
            vectors=power,
        )
        result["ports"] = {key: [value.real, value.imag] for key, value in (("S11", wave.s11), ("S21", wave.s21))}
        metrics.extend(
            [
                ["Reflection", abs(wave.s11) ** 2],
                ["Transmission", abs(wave.s21) ** 2],
                ["S11 phase (°)", float(np.angle(wave.s11, deg=True))],
                ["S21 phase (°)", float(np.angle(wave.s21, deg=True))],
                ["Free edges", wave.unknowns],
                ["Relative residual", wave.residual],
                ["Min. steps / λ", float(wavelength / (max(index) * max(spacing)))],
            ]
        )
        return result
    contacts = project.get("contacts", {})
    if not isinstance(contacts, dict):
        raise ValueError("Invalid boundary assignments.")
    interfaces = None

    def prescribe(*, solver, key, default, value):
        """Apply a domain plane or validated triangles from this exact fitted mesh."""
        nonlocal interfaces
        target = contacts.get(key, default)
        if isinstance(target, str):
            if target not in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
                raise ValueError("Choose a domain face.")
            solver.set_dirichlet(boundary=target, value=value)
            return
        if not isinstance(target, dict) or target.get("meshId") != result["meshId"]:
            raise ValueError(f"Mesh changed. Reselect the {key} faces in Physics.")
        triangles = np.asarray(target.get("faces"))
        if triangles.ndim != 2 or triangles.shape[1] != 3 or not len(triangles) or triangles.dtype.kind not in "iu":
            raise ValueError("Select triangles on the fitted mesh.")
        if interfaces is None:
            # Faces occurring once in a region lie on an exterior or material interface.
            interfaces = set()
            for label in np.unique(labels):
                group = cells[labels == label]
                faces = np.concatenate([np.delete(group, i, axis=1) for i in range(4)])
                unique, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
                interfaces.update(map(tuple, unique[counts == 1]))
        if any(tuple(sorted(face)) not in interfaces for face in triangles):
            raise ValueError("Select exterior or material interface triangles.")
        solver.set_fixed_nodes(nodes=np.unique(triangles), value=value)

    bias = None
    if mode in ("static", "current", "joule"):
        if progress:
            progress(stage="Electrostatics" if mode == "static" else "DC conduction")
        electric = ElectrostaticSolver(mesh=mesh, permittivity=coefficient(key="eps")) if mode == "static" else CurrentSolver(mesh=mesh, conductivity=coefficient(key="sigma"))
        axis = project["electrodes"]
        if axis not in ("x", "y", "z"):
            raise ValueError("Choose an electrode axis.")
        prescribe(solver=electric, key="terminal", default=axis + "_min", value=_number(value=project["voltage"]))
        prescribe(solver=electric, key="ground", default=axis + "_max", value=0)
        bias = electric.solve()
        display(name="Potential", unit="V", values=bias.values, nodal=True)
        display(
            name="Electric field",
            unit="V/m",
            values=np.linalg.norm(bias.electric_field, axis=1),
            vectors=bias.electric_field,
        )
        if mode != "static":
            display(
                name="Current density",
                unit="A/m²",
                values=np.linalg.norm(bias.flux, axis=1),
                vectors=bias.flux,
            )
            display(name="Joule heating", unit="W/m³", values=bias.joule_heating)
            metrics.append(["Joule power (W)", bias.dissipated_power])
    if mode in ("heat", "joule"):
        if progress:
            progress(stage="Steady heat transfer")
        heat = ThermalSolver(mesh=mesh, conductivity=coefficient(key="k"))
        sink = project["sink"]
        if sink not in ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max"):
            raise ValueError("Choose a cooled face.")
        prescribe(solver=heat, key="sink", default=sink, value=_number(value=project["temperature"], low=0))
        heat.add_heat_source(power_density=coefficient(key="q", low=-1e20, high=1e20))
        if bias is not None:
            heat.add_joule_heating(current=bias)
        thermal = heat.solve()
        display(
            name="Heat flux",
            unit="W/m²",
            values=np.linalg.norm(thermal.flux, axis=1),
            vectors=thermal.flux,
        )
        display(name="Temperature", unit="K", values=thermal.values, nodal=True)
        fields.insert(0, fields.pop())
        metrics.append(["Peak temperature (K)", float(thermal.values.max())])
    return result
