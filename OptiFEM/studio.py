"""Local browser workspace. Launch with the OptiFEM command."""

import argparse
import base64
import json
from dataclasses import dataclass, replace
from functools import lru_cache
import numpy as np
from .eme import eigenmode_expansion
from .geometries import DirectionalCoupler, StepIndexFiber, StripWaveguide
from .maxwell import MaxwellSolver
from .meshes import rectangle_mesh
from .symmetry import Rotation
from .tracking import track_modes
from .multiphysics import CurrentSolver, ThermalSolver, ElectrostaticSolver, ThermalProperties, ElectricalProperties, MultiphysicsMaterial

_PRESETS = {
    "Directional coupler": (0.5, 0.22, 0.2, 3.48, 1.44, 2.5, 30, 2),
    "Silicon strip": (0.5, 0.22, 0, 3.48, 1.44, 2.5, 30, 2),
    "Step-index fiber": (4.1, 25, 0, 1.4507, 1.444, 1.4475, 5, 1),
    "Heated strip": (0.5, 0.22, 2, 3.48, 1.44, 2.5, 24, 1),
    "Pockels strip": (0.8, 0.4, 5, 2.2, 1.44, 1.95, 20, 1),
    "EME cavity": (2, 1.2, 3, 2, 1.45, 1.96, 12, 1),
}
_LABELS = ("Width (µm)", "Height (µm)", "Gap (µm)", "Core index", "Cladding index", "Target index", "Resolution", "Modes")
_FIELDS = ("Intensity", "Axial flux", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


_COEFFICIENTS = (
    ("sigma", "Core σ (S/m)", 25),
    ("kappa", "Core k (W/m/K)", 5),
    ("dndt", "dn/dT (1/K)", 1.8e-4),
    ("epsilon", "Static εᵣ", 28),
    ("r11", "r₁₁ (pm/V)", 30),
)


_PARAMETERS = ("width", "height", "gap", "core", "cladding", "target", "resolution", "count")
_SECTION_INPUTS = ("preset", *_PARAMETERS, "wavelength", "order", "symmetry")
_INPUTS = (*_SECTION_INPUTS, *(key for key, _, _ in _COEFFICIENTS))


def _symmetries(*, preset):
    """Return the domain reductions available for a Studio preset."""
    symmetries = ["Full domain"]
    if preset in ("Step-index fiber", "Directional coupler", "Silicon strip"):
        symmetries.extend(["Ex parity", "Ey parity"])
    if preset == "Step-index fiber":
        symmetries.append("C4 · m = 1")
    return symmetries


def _read_project(*, contents):
    """Read versioned Studio input values without executing or solving a project.

    Parameters
    ----------
    contents : str
        Base64 upload URL for a JSON study, limited to 16 KiB.

    Returns
    -------
    dict
        Finite scalar inputs. The solver checks physical limits on Run.
    """
    if not isinstance(contents, str) or len(contents) > 22000:
        raise ValueError("Invalid study size.")
    payload = base64.b64decode(contents.partition(",")[2], validate=True)
    if len(payload) > 16384:
        raise ValueError("Invalid study size.")
    data = json.loads(payload)
    return _validate_project(data=data)


def _validate_project(*, data):
    """Validate a version 1 study for both file and browser requests."""
    if not isinstance(data, dict) or data.get("optifem") != 1:
        raise ValueError("Unsupported study format.")
    values = data["settings"]
    if not isinstance(values, dict) or set(values) != set(_INPUTS) or values["preset"] not in _PRESETS:
        raise ValueError("Unknown study parameters.")
    if values["symmetry"] not in _symmetries(preset=values["preset"]) or values["order"] not in (1, 2):
        raise ValueError("Unknown solver selection.")
    for key in set(_INPUTS) - {"preset", "symmetry"}:
        value = values[key]
        if type(value) not in (int, float) or not np.isfinite(float(value)):
            raise ValueError("Expected finite numerical settings.")
    return values


@dataclass(frozen=True, kw_only=True)
class _BiasStudy:
    """Static maps in SI units and tracked optical shifts for a strip."""

    fields: dict
    shift: np.ndarray
    metrics: tuple

    @classmethod
    def solve(cls, *, preset, geometry, voltage, settings, sigma, kappa, dndt, epsilon, r11):
        """Compare a driven strip to the zero-bias mode on the same triangles."""
        if voltage is None or not np.isfinite(voltage) or abs(voltage) > 20:
            raise ValueError("Choose a bias between −20 and 20 V.")
        if settings.keys() & {"symmetry_x", "symmetry_y", "rotation"}:
            raise ValueError("Use the full domain for the biased strip.")
        section = StripWaveguide(**geometry).mesh()
        # Illustrative isotropic media. The field is along x at parallel plate electrodes.
        thermal = preset == "Heated strip"
        if thermal:
            electrical = CurrentSolver(mesh=section, conductivity={"background": 5, "strip": sigma})
            material = MultiphysicsMaterial(optical=geometry["core"], thermal=ThermalProperties(conductivity=kappa, thermo_optic_coefficient=dndt))
        else:
            tensor = np.zeros((6, 3))
            tensor[0, 0] = r11 * 1e-12
            electrical = ElectrostaticSolver(mesh=section, permittivity={"background": 3.9, "strip": epsilon})
            material = MultiphysicsMaterial(optical=geometry["core"], electrical=ElectricalProperties(pockels=tensor))
        electrical.set_voltage(boundary="x_min", voltage=voltage)
        electrical.set_voltage(boundary="x_max", voltage=0)
        bias = electrical.solve()
        maps = {"Potential": (bias.cell_values, "V"), "Electric field": (np.linalg.norm(bias.electric_field, axis=1), "V/m")}
        if thermal:
            heat = ThermalSolver(mesh=section, conductivity={"background": 1.4, "strip": kappa})
            heat.set_temperature(boundary="y_min", temperature=293.15)
            heat.add_joule_heating(current=bias)
            temperature = heat.solve()
            maps.update({"Temperature": (temperature.cell_values, "K"), "Joule heating": (bias.joule_heating, "W/m³")})
            metrics = (("Peak temperature", f"{temperature.values.max():.2f} K"), ("Joule power", f"{bias.dissipated_power:.4g} W/m"))
            options = dict(temperature=temperature)
        else:
            metrics = (("Peak electric field", f"{maps['Electric field'][0].max():.3g} V/m"),)
            options = dict(electric_field=bias)
        driven = replace(section, models=(section.models[0], material))
        reference = section.solve(**settings)
        modes = track_modes(results=[reference, driven.solve(**settings, **options)], minimum_overlap=0.8)[-1]
        return modes, cls(fields=maps, shift=(modes.effective_indices - reference.effective_indices).real, metrics=metrics)


@lru_cache(maxsize=4)
def _simulate(*, preset, width, height, gap, core, cladding, target, resolution, count, wavelength, order, symmetry, sigma=25, kappa=5, dndt=1.8e-4, epsilon=28, r11=30):
    """Solve bounded local presets with lengths in µm and wavelength in nm."""
    if preset not in _PRESETS or any(value is None or not np.isfinite(value) or value <= 0 for value in (width, height, core, cladding, target, resolution, count, wavelength)):
        raise ValueError("Enter positive dimensions, indices and solver settings.")
    if preset == "Heated strip" and (sigma is None or sigma <= 0 or kappa is None or kappa <= 0 or dndt is None):
        raise ValueError("Check the thermal and electrical coefficients in Coupling.")
    if preset == "Pockels strip" and (epsilon is None or epsilon <= 0 or r11 is None):
        raise ValueError("Enter positive permittivity and a Pockels coefficient in Coupling.")
    if preset == "Step-index fiber" and height <= width:
        raise ValueError("Outer radius must exceed core radius.")
    if not 1 <= count <= 6 or int(count) != count or not 2 <= resolution <= (10 if preset == "Step-index fiber" else 48) or int(resolution) != resolution:
        raise ValueError("Use 1–6 modes and resolution 2–48 (2–10 for fibers).")
    width, height = width * 1e-6, height * 1e-6
    settings = dict(wavelength=wavelength * 1e-9, target_index=target, order=order, count=int(count))
    if symmetry == "C4 · m = 1":
        if preset != "Step-index fiber":
            raise ValueError("Choose a circular fiber for C4 rotation.")
        settings["rotation"] = Rotation(sectors=4, harmonic=1)
    elif symmetry != "Full domain":
        settings.update(symmetry_x="electric" if symmetry == "Ex parity" else "magnetic", symmetry_y="magnetic" if symmetry == "Ex parity" else "electric")
    resolution = int(resolution)
    if preset in ("Directional coupler", "EME cavity") and (gap is None or not 0 < gap <= 10000):
        raise ValueError("Enter a positive gap or cavity length up to 10,000 µm.")
    if preset == "EME cavity":
        if symmetry != "Full domain":
            raise ValueError("Use the full domain for the cavity preset.")
        mesh = rectangle_mesh(size=(width, height), shape=(resolution, max(2, round(resolution * min(1, height / width)))))
        solver = MaxwellSolver(space=mesh, order=order)
        inside = solver.solve(refractive_index=core, **{k: v for k, v in settings.items() if k != "order"})
        ports = solver.solve(refractive_index=cladding, wavelength=settings["wavelength"], target_index=cladding * 0.965, count=int(count))
        lengths = np.linspace(0, gap, 101)
        stack = [eigenmode_expansion(sections=[ports, inside, ports], lengths=[0, length * 1e-6, 0]) for length in lengths]
        return inside, (lengths, np.stack([s.transmission.sum(axis=0) for s in stack]), np.stack([s.reflection.sum(axis=0) for s in stack]), stack[-1].mismatch.max())
    if preset == "Step-index fiber":
        if height > 100 * width:
            raise ValueError("Outer radius must be at most 100 core radii in the studio.")
        guide = StepIndexFiber(core_radius=width, outer_radius=height, core=core, cladding=cladding, resolution=resolution)
    else:
        span = 2 * width + gap * 1e-6 if preset == "Directional coupler" else width
        geometry = dict(width=width, height=height, core=core, background=cladding, resolution=resolution, size=(span + 1.6e-6, height + 1.4e-6))
        if preset in ("Heated strip", "Pockels strip"):
            return _BiasStudy.solve(preset=preset, geometry=geometry, voltage=gap, settings=settings, sigma=sigma, kappa=kappa, dndt=dndt, epsilon=epsilon, r11=r11)
        guide = StripWaveguide(**geometry) if preset == "Silicon strip" else DirectionalCoupler(gap=gap * 1e-6, **geometry)
    return guide.solve(**settings), None


@lru_cache(maxsize=4)
def _raster(*, space):
    """Locate pixels inside triangles without averaging across interfaces."""
    points = space.points * 1e6
    cells = space.cells
    faces = cells if space.order == 1 else cells[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]].reshape(-1, 3)
    pitch = np.ptp(points, axis=0).max() / 360
    x, y = [np.arange(axis.min() + pitch / 2, axis.max(), pitch) for axis in points.T]
    if min(len(x), len(y)) < 2:
        raise ValueError("Use a less elongated cross section for the field display.")
    owners = np.full((len(y), len(x)), -1)
    for index, (a, b, c) in enumerate(points[faces]):
        corners = np.array([a, b, c])
        low, high = corners.min(axis=0), corners.max(axis=0)
        left, right = np.searchsorted(x, [low[0], high[0]], side="right")
        bottom, top = np.searchsorted(y, [low[1], high[1]], side="right")
        u = x[None, left:right] - a[0]
        v = y[bottom:top, None] - a[1]
        first, second = b - a, c - a
        det = first[0] * second[1] - first[1] * second[0]
        alpha = (u * second[1] - v * second[0]) / det
        beta = (v * first[0] - u * first[1]) / det
        owners[bottom:top, left:right][(alpha >= -1e-10) & (beta >= -1e-10) & (alpha + beta <= 1 + 1e-10)] = index // (4 if space.order == 2 else 1)
    return x, y, owners


def _figures(*, modes, cavity, number, quantity, part, overlays, direction="Auto", probe=None, geometry=None):
    """Return a cell field map and a probe cut or EME length scan."""
    import plotly.graph_objects as go

    electric = modes.electric[:, :, number]
    magnetic = modes.magnetic[:, :, number]
    if isinstance(cavity, _BiasStudy) and quantity in cavity.fields:
        values, unit = cavity.fields[quantity]
    elif quantity == "Intensity":
        values = np.sum(abs(electric) ** 2, axis=1)
        unit = "V²/m²"
    elif quantity == "Axial flux":
        values = 0.5 * (electric[:, 0] * magnetic[:, 1].conj() - electric[:, 1] * magnetic[:, 0].conj()).real
        unit = "W/m²"
    else:
        phasor = (electric if quantity[0] == "E" else magnetic)[:, "xyz".index(quantity[1])]
        values = {"Magnitude": np.abs, "Real": np.real, "Imaginary": np.imag, "Phase": np.angle}[part](phasor)
        unit = "rad" if part == "Phase" else ("V/m" if quantity[0] == "E" else "A/m")
    if "Log" in overlays:
        values = np.log10(np.maximum(abs(values), max(float(abs(values).max()) * 1e-10, 1e-30)))
        unit = "log₁₀ |" + unit + "|"
    x, y, owners = _raster(space=modes.space)
    image = np.where(owners >= 0, values[owners], np.nan)
    signed = values.min() < 0 and "Log" not in overlays
    palette = ["#101930", "#233576", "#633a9b", "#af4086", "#ef6855", "#ffae49", "#fff4a8"]
    if quantity in ("Potential", "Electric field"):
        palette = "Viridis"
    if signed:
        palette = "RdBu_r"
    phase = part == "Phase" and quantity in _FIELDS[2:] and "Log" not in overlays
    if phase:
        palette = "Twilight"
    scale = dict(zmin=-np.pi, zmax=np.pi) if phase else dict(zmid=0 if signed else None)
    if np.ptp(values) == 0:
        scale = dict(zmin=min(0, values[0]), zmax=max(0, values[0]) or 1)
    tick_format = ".4~s" if np.max(abs(values)) >= 1e4 else ".5~g"
    field = go.Figure(
        go.Heatmap(
            x=x,
            y=y,
            z=image,
            colorscale=palette,
            **scale,
            colorbar=dict(title=dict(text=unit, side="top"), thickness=11, len=0.88, outlinewidth=0, ticklen=4, tickcolor="#708193", tickformat=tick_format),
            hoverongaps=False,
            hovertemplate="x %{x:.3f} µm · y %{y:.3f} µm<br>%{z:.5g} " + unit + "<extra></extra>",
        )
    )
    if "Mesh" in overlays:
        ring = modes.space.cells[:, [0, 3, 1, 4, 2, 5, 0] if modes.space.order == 2 else [0, 1, 2, 0]]
        lines = np.full((len(ring), ring.shape[1] + 1, 2), np.nan)
        lines[:, :-1] = modes.space.points[ring] * 1e6
        u, v = lines.reshape(-1, 2).T
        field.add_scatter(x=u, y=v, mode="lines", line=dict(width=0.6, color="rgba(210,240,255,.48)"), hoverinfo="skip")
    if geometry and "Core" in overlays:
        preset = geometry["preset"]
        radius = geometry["width"]
        outline = dict(line=dict(color="white", width=1.5), opacity=0.85)
        if preset == "Step-index fiber":
            field.add_shape(type="circle", x0=-radius, x1=radius, y0=-radius, y1=radius, **outline)
        elif preset != "EME cavity":
            offset = (radius + geometry["gap"]) / 2 if preset == "Directional coupler" else 0
            for center in [-offset, offset] if offset else [0]:
                field.add_shape(type="rect", x0=center - radius / 2, x1=center + radius / 2, y0=-geometry["height"] / 2, y1=geometry["height"] / 2, **outline)
    style = dict(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#c0c6ce", size=11, family="Arial, sans-serif"), hoverlabel=dict(bgcolor="#252a31", font_color="white"))
    field.update_layout(**style, uirevision=str(geometry), margin=dict(t=12, l=51, r=6, b=47), showlegend=False, xaxis=dict(title="x (µm)", constrain="domain"), yaxis=dict(title="y (µm)", scaleanchor="x", constrain="domain"))
    # Constrain the view to the mesh even when an outline crosses a symmetry plane.
    bounds = modes.space.points * 1e6
    field.update_xaxes(range=[bounds[:, 0].min(), bounds[:, 0].max()], domain=[0, 1], showgrid=False, zeroline=False, title_standoff=8)
    field.update_yaxes(range=[bounds[:, 1].min(), bounds[:, 1].max()], domain=[0, 1], showgrid=False, zeroline=False, title_standoff=8)
    profile = go.Figure()
    if cavity is None or isinstance(cavity, _BiasStudy):
        vertical = direction == "Vertical" or (direction == "Auto" and quantity == "Temperature")
        axis, samples, lines = ("x", x, image.T) if vertical else ("y", y, image)
        index = len(x) // 2 if vertical else np.nanargmax(abs(image)) // len(x)
        if probe:
            index = np.argmin(abs(samples - probe[axis]))
        coordinate = samples[index]
        # Two strokes keep the probe legible over both ends of a color scale.
        for color, width in (("rgba(10,22,32,.65)", 2.5), ("white", 1.4)):
            stroke = dict(line_dash="dot", line_color=color, line_width=width)
            if vertical:
                field.add_vline(x=coordinate, **stroke)
            else:
                field.add_hline(y=coordinate, **stroke)
        profile.add_scatter(x=y if vertical else x, y=lines[index], mode="lines", line=dict(color="#78bbf9", width=2), hovertemplate="%{x:.3f} µm<br>%{y:.5g} " + unit + "<extra></extra>")
        profile.update_layout(xaxis_title="y (µm)" if vertical else "x (µm)", yaxis_title=unit)
        title = f"{'Vertical' if vertical else 'Horizontal'} cut · {axis} = {coordinate:.3g} µm"
    else:
        lengths, transmission, reflection, mismatch = cavity
        for trace, label, color in ((transmission, "Transmission", "#78bbf9"), (reflection, "Reflection", "#ffab68")):
            profile.add_scatter(x=lengths, y=trace[:, number], name=label, mode="lines", line=dict(color=color))
        profile.update_layout(xaxis_title="Cavity length (µm)", yaxis_title="Power fraction", legend=dict(orientation="h", y=1.3))
        title = f"Port {number + 1} · mismatch {mismatch:.1e}"
    profile.update_layout(**style, margin=dict(t=8, l=52, r=15, b=40))
    profile.update_xaxes(title_standoff=5, gridcolor="#32373e", zeroline=False, nticks=5, automargin=True)
    profile.update_yaxes(title_standoff=5, gridcolor="#32373e", zeroline=False, nticks=5, automargin=True, tickformat=tick_format if cavity is None or isinstance(cavity, _BiasStudy) else ".3~g")
    return field, profile, title


def preset_view(*, request):
    """Render a version 1 study with an optional probe and display settings.

    Parameters
    ----------
    request : dict
        Versioned settings plus mode number, field, representation and cuts.

    Returns
    -------
    dict
        Two Plotly figures, diagnostics, mode choices and CSV text.
    """
    from plotly.io import to_json

    settings = _validate_project(data=request)
    modes, cavity = _simulate(**settings)
    number = request.get("mode", 0)
    if type(number) is not int or not 0 <= number < len(modes.effective_indices):
        raise ValueError("Select an available mode.")
    quantities = list(_FIELDS)
    if isinstance(cavity, _BiasStudy):
        quantities = [*cavity.fields, *quantities]
    quantity = request.get("quantity") or {"Heated strip": "Temperature", "Pockels strip": "Electric field"}.get(settings["preset"], "Intensity")
    if quantity not in quantities:
        raise ValueError("Select an available quantity.")
    field, profile, title = _figures(modes=modes, cavity=cavity, number=number, quantity=quantity, part=request.get("part", "Magnitude"), overlays=request.get("overlays", ["Core"]), direction=request.get("direction", "Auto"), probe=request.get("probe"), geometry=settings)
    if request.get("light"):
        for figure in (field, profile):
            figure.update_layout(template="plotly_white", font_color="#36485c")
            figure.update_xaxes(gridcolor="#d9e0e8")
            figure.update_yaxes(gridcolor="#d9e0e8")
        profile.data[0].line.color = "#135ba8"
    metrics = [("Effective area", f"{modes.effective_area[number] * 1e12:.5g} µm²"), ("Residual", f"{modes.residuals[number]:.2e}"), ("Triangles", f"{len(modes.space.cells):,}")]
    if isinstance(cavity, _BiasStudy):
        metrics[:0] = [*cavity.metrics, ("Δ effective index", f"{cavity.shift[number]:+.5g}")]
    elif cavity is not None:
        metrics.insert(0, ("Transmission", f"{cavity[1][-1, number]:.2%}"))
    # Lists keep the pinned reference usable across Plotly's binary array versions.
    curves = [dict(x=t.x.tolist(), y=t.y.tolist(), name=t.name or quantity) for t in profile.data]
    if isinstance(cavity, _BiasStudy):
        rows = ["mode,wavelength_m,bias_V,n_real,delta_n_real,effective_area_m2,residual"] + [
            f"{i + 1},{modes.wavelength},{settings['gap']},{index.real},{cavity.shift[i]},{area},{residual}" for i, (index, area, residual) in enumerate(zip(modes.effective_indices, modes.effective_area, modes.residuals))
        ]
    elif cavity is not None:
        lengths, transmission, reflection, _ = cavity
        rows = ["length_um,port_mode,transmission,reflection"] + [f"{length},{i + 1},{t},{r}" for length, ts, rs in zip(lengths, transmission, reflection) for i, (t, r) in enumerate(zip(ts, rs))]
    else:
        rows = ["mode,wavelength_m,n_real,n_imag,effective_area_m2,residual"] + [f"{i + 1},{modes.wavelength},{index.real},{index.imag},{area},{residual}" for i, (index, area, residual) in enumerate(zip(modes.effective_indices, modes.effective_area, modes.residuals))]
    return dict(field=json.loads(to_json(field)), profile=json.loads(to_json(profile)), curves=curves, title=title, quantity=quantity, quantities=quantities, metrics=metrics, indices=modes.effective_indices.real.tolist(), csv="\n".join(rows))


def create_app():
    """Create the local browser application without starting the server.

    Returns
    -------
    fastapi.FastAPI
        Offline editor, legacy examples, REST and WebSocket solver endpoints.
        Install the optional GUI dependencies to use this factory.
    """
    from .server import application

    return application()


def main() -> None:
    """Launch the browser workspace on the loopback interface."""
    parser = argparse.ArgumentParser(description="Launch OptiFEM Studio on localhost.")
    parser.add_argument("--port", type=int, default=8050, help="Local port (default 8050)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535")
    try:
        import uvicorn

        app = create_app()
    except ModuleNotFoundError as error:
        if error.name not in ("uvicorn", "websockets", "fastapi", "starlette", "plotly"):
            raise
        parser.error('Install the GUI with python -m pip install "OptiFEM[gui]"')
    uvicorn.run(app, host="127.0.0.1", port=args.port, ws="websockets-sansio", access_log=False)


if __name__ == "__main__":
    main()
