"""Studio project geometry, boundary data and shared-mesh field calculations."""

from time import perf_counter
import numpy as np
from .waveguide import Waveguide
from .multiphysics import CurrentSolver, ElectricalProperties, ElectrostaticSolver, MultiphysicsMaterial, ThermalProperties, ThermalSolver


def _number(*, value, low=-1e18, high=1e18):
    """Check a finite JSON scalar within the editor's inclusive range."""
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"Enter a number from {low:g} to {high:g}.")
    return value


def _medium(*, data):
    """Convert one object's display units to a material in SI units."""
    tensor = np.zeros((6, 3))
    tensor[0, 0] = _number(value=data["r"]) * 1e-12
    return MultiphysicsMaterial(
        optical=_number(value=data["n"], low=1e-4, high=100),
        thermal=ThermalProperties(conductivity=_number(value=data["k"], low=1e-12), thermo_optic_coefficient=_number(value=data["dn"])),
        electrical=ElectricalProperties(relative_permittivity=_number(value=data["eps"], low=1e-12), conductivity=_number(value=data["sigma"], low=1e-18), pockels=tensor if tensor.any() else None),
    )


def _boundaries(*, solver, conditions):
    """Apply the left, right, bottom and top conditions in SI units."""
    if len(conditions) != 4:
        raise ValueError("Provide four boundary conditions.")
    for face, condition in zip(("x_min", "x_max", "y_min", "y_max"), conditions):
        kind = condition["type"]
        value = _number(value=condition["value"])
        if kind == "fixed":
            solver.set_dirichlet(boundary=face, value=value)
        elif kind == "flux":
            solver.set_neumann(boundary=face, flux=value)
        elif kind == "film" and isinstance(solver, ThermalSolver):
            solver.set_robin(boundary=face, coefficient=value, ambient=_number(value=condition["ambient"], low=0))
        elif kind != "free":
            raise ValueError("Unknown boundary condition.")


def calculate(*, project, solve, progress=None):
    """Mesh or solve a local Studio project.

    Parameters
    ----------
    project : dict
        Version 2 document. Coordinates in µm, wavelength in nm, Pockels
        coefficient in pm/V and other material and boundary data in SI.
    solve : bool
        Run the enabled physics in electrical, thermal, optical order.

    progress : callable, optional
        Receive stage names before each enabled physics solve.

    Returns
    -------
    dict
        Coordinates in µm, zero-based triangles, region indices, scalar
        samples in triangle order, mode diagnostics and field units.
    """
    start = perf_counter()
    if project["format"] != 2 or not isinstance(project["items"], list) or len(project["items"]) > 24:
        raise ValueError("Choose an OptiFEM project with at most 24 shapes.")
    study = project["study"]
    resolution = study["res"]
    if type(resolution) is not int or not 4 <= resolution <= 64:
        raise ValueError("Choose a mesh resolution from 4 to 64.")
    size = np.array([_number(value=project[key], low=0.001, high=1e5) for key in ("w", "h")])
    guide = Waveguide(size=size * 1e-6, background=_medium(data=project["bg"]), resolution=resolution)
    operations = []
    sources = [project["bg"]]
    for index, item in enumerate(project["items"], 1):
        center = np.array([_number(value=item[key]) for key in ("x", "y")])
        extent = np.array([_number(value=item[key], low=1e-6) for key in ("w", "h")])
        if np.any(abs(center) + extent / 2 > size / 2 + 1e-10):
            raise ValueError(f"Shape {index} extends outside the domain. Resize the domain or move the shape.")
        options = dict(name=f"region{index}", material=_medium(data=item["mat"]))
        position = center * 1e-6
        width, height = extent * 1e-6
        kind = item["kind"]
        if kind == "rectangle":
            guide.add_rectangle(**options, width=width, height=height, position=position)
        elif kind in ("circle", "ellipse"):
            if kind == "circle" and width != height:
                raise ValueError("A circle needs equal diameters.")
            guide.add_ellipse(**options, radii=(width / 2, height / 2), position=position)
        elif kind == "polygon":
            if not 3 <= len(item["points"]) <= 16:
                raise ValueError("Use 3 to 16 polygon vertices.")
            vertices = np.asarray(item["points"], dtype=float)
            if vertices.shape != (len(vertices), 2) or not np.all(np.abs(vertices) <= 0.50000001):
                raise ValueError("Invalid polygon coordinates.")
            guide.add_polygon(**options, vertices=(center + vertices * extent) * 1e-6)
        else:
            raise ValueError("Unknown drawing tool.")
        operations.append(item["op"])
        sources.append(item["mat"])
    if progress is not None:
        progress(stage="Generating mesh")
    section = guide.mesh(region_operations=operations)
    if len(section.space.cells) > 80000:
        raise ValueError("Simplify the geometry or reduce the resolution for interactive viewing.")
    space = section.space
    fields = []
    metrics = []
    observables = []
    result = dict(points=(space.points * 1e6).tolist(), cells=space.cells.tolist(), labels=section.labels.tolist(), fields=fields, metrics=metrics, observables=observables)
    if not solve:
        return result
    physics = project["physics"]
    boundaries = project["bc"]
    bias = temperature = None
    if physics["electric"] != "off":
        current = physics["electric"] == "current"
        if not current and physics["electric"] != "static":
            raise ValueError("Choose DC current or electrostatics.")
        if progress is not None:
            progress(stage="Electrical field")
        electrical = CurrentSolver(mesh=section) if current else ElectrostaticSolver(mesh=section)
        _boundaries(solver=electrical, conditions=boundaries["electric"])
        bias = electrical.solve()
        fields.extend([dict(name="Potential", unit="V", values=bias.cell_values.tolist()), dict(name="Electric field", unit="V/m", values=np.linalg.norm(bias.electric_field, axis=1).tolist())])
        observables.append(("Peak electric field (V/m)", float(np.max(np.linalg.norm(bias.electric_field, axis=1)))))
        if current:
            observables.append(("Joule power (W/m)", float(bias.dissipated_power)))
            fields.append(dict(name="Joule heating", unit="W/m³", values=bias.joule_heating.tolist()))
            metrics.append(["Joule power", f"{bias.dissipated_power:.5g} W/m"])
    if physics["heat"] is True:
        if progress is not None:
            progress(stage="Heat transfer")
        thermal = ThermalSolver(mesh=section)
        _boundaries(solver=thermal, conditions=boundaries["heat"])
        thermal.add_heat_source(power_density=np.array([_number(value=data["q"]) for data in sources])[section.labels])
        if physics["electric"] == "current":
            thermal.add_joule_heating(current=bias)
        temperature = thermal.solve()
        fields.insert(0, dict(name="Temperature", unit="K", values=temperature.cell_values.tolist()))
        observables.append(("Peak temperature (K)", float(temperature.values.max())))
        metrics.append(["Peak temperature", f"{temperature.values.max():.6g} K"])
    if physics["optical"] is True:
        order = study["order"]
        count = study["count"]
        if type(order) is not int or order not in (1, 2) or type(count) is not int or not 1 <= count <= 6:
            raise ValueError("Choose optical order 1 or 2 and 1–6 modes.")
        if len(space.cells) * order**2 > 26000:
            raise ValueError("Reduce mesh resolution or optical order for the interactive solver.")
        target = _number(value=study["target"], low=0, high=100)
        if target == 0:
            target = max(sources[i]["n"] for i in np.unique(section.labels)) * 0.97
        # A DC field can heat a conductor with no electro-optic response.
        has_response = any(sources[i]["r"] != 0 for i in np.unique(section.labels))
        if progress is not None:
            progress(stage="Optical modes")
        modes = section.solve(wavelength=_number(value=study["wavelength"], low=1, high=1e8) * 1e-9, target_index=target, order=order, count=count, temperature=temperature, electric_field=bias if has_response else None, symmetry_x=boundaries["left"], symmetry_y=boundaries["bottom"])
        for index, neff in enumerate(modes.effective_indices):
            label = f"Mode {index + 1}"
            electric = modes.electric[:, :, index]
            observables[2 * index : 2 * index] = [(label + " Re(neff)", float(neff.real)), (label + " area (µm²)", float(modes.effective_area[index] * 1e12))]
            metrics.extend([[label + " · Re(nₑff)", f"{neff.real:.8f}"], [label + " · area", f"{modes.effective_area[index] * 1e12:.5g} µm²"], [label + " · residual", f"{modes.residuals[index]:.2e}"]])
            fields.append(dict(name=label + " · |E|²", unit="V²/m²", values=np.sum(abs(electric) ** 2, axis=1).tolist()))
            for axis, component in zip("xyz", electric.T):
                fields.append(dict(name=label + " · |E" + axis + "|", unit="V/m", values=abs(component).tolist()))
    if not fields:
        raise ValueError("Select at least one physics model.")
    result["seconds"] = perf_counter() - start
    return result
