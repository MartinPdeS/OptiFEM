"""Local Plotly Dash workspace. Launch with the OptiFEM command."""

import argparse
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
_LABELS = ("Width · µm", "Height · µm", "Gap · µm", "Core index", "Cladding index", "Target index", "Resolution", "Modes")
_FIELDS = ("Intensity", "Axial flux", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


@dataclass(frozen=True, kw_only=True)
class _BiasStudy:
    """Static maps in SI units and tracked optical shifts for a strip."""

    fields: dict
    shift: np.ndarray
    metrics: tuple

    @classmethod
    def solve(cls, *, preset, geometry, voltage, settings):
        """Compare a driven strip to the zero-bias mode on the same triangles."""
        if voltage is None or not np.isfinite(voltage) or abs(voltage) > 20:
            raise ValueError("Choose a bias between −20 and 20 V.")
        if settings.keys() & {"symmetry_x", "symmetry_y", "rotation"}:
            raise ValueError("Use the full domain for the biased strip.")
        section = StripWaveguide(**geometry).mesh()
        # Illustrative isotropic media. The field is along x at parallel plate electrodes.
        thermal = preset == "Heated strip"
        tensor = np.zeros((6, 3))
        tensor[0, 0] = 30e-12
        if thermal:
            electrical = CurrentSolver(mesh=section, conductivity={"background": 5, "strip": 25})
            material = MultiphysicsMaterial(optical=geometry["core"], thermal=ThermalProperties(conductivity=5, thermo_optic_coefficient=1.8e-4))
        else:
            electrical = ElectrostaticSolver(mesh=section, permittivity={"background": 3.9, "strip": 28})
            material = MultiphysicsMaterial(optical=geometry["core"], electrical=ElectricalProperties(pockels=tensor))
        electrical.set_voltage(boundary="x_min", voltage=voltage)
        electrical.set_voltage(boundary="x_max", voltage=0)
        bias = electrical.solve()
        maps = {"Potential": (bias.cell_values, "V"), "Electric field": (np.linalg.norm(bias.electric_field, axis=1), "V/m")}
        if thermal:
            heat = ThermalSolver(mesh=section, conductivity={"background": 1.4, "strip": 5})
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
def _simulate(*, preset, width, height, gap, core, cladding, target, resolution, count, wavelength, order, symmetry):
    """Solve bounded local presets with lengths in µm and wavelength in nm."""
    if preset not in _PRESETS or any(value is None or not np.isfinite(value) or value <= 0 for value in (width, height, core, cladding, target, resolution, count, wavelength)):
        raise ValueError("Enter positive dimensions, indices and solver settings.")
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
            return _BiasStudy.solve(preset=preset, geometry=geometry, voltage=gap, settings=settings)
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


def _figures(*, modes, cavity, number, quantity, part, overlays):
    """Return a cell field map and a horizontal cut or EME length scan."""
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
    palette = ["#0c1330", "#282668", "#513ba0", "#ae4395", "#ed6f70", "#ffb65c", "#fff7b2"]
    field = go.Figure(go.Heatmap(x=x, y=y, z=image, colorscale="RdBu_r" if signed else palette, zmid=0 if signed else None, colorbar=dict(title=unit, thickness=10, len=0.88, outlinewidth=0), hovertemplate="x %{x:.3f} µm · y %{y:.3f} µm<br>%{z:.4g} " + unit + "<extra></extra>"))
    if "Mesh" in overlays:
        ring = modes.space.cells[:, [0, 3, 1, 4, 2, 5, 0] if modes.space.order == 2 else [0, 1, 2, 0]]
        lines = np.full((len(ring), ring.shape[1] + 1, 2), np.nan)
        lines[:, :-1] = modes.space.points[ring] * 1e6
        u, v = lines.reshape(-1, 2).T
        field.add_scatter(x=u, y=v, mode="lines", line=dict(width=0.6, color="rgba(210,240,255,.48)"), hoverinfo="skip")
    field.update_layout(paper_bgcolor="#0c1330", plot_bgcolor="#0c1330", margin=dict(t=14, l=54, r=14, b=44), font=dict(color="#c5cee9", size=11), showlegend=False, xaxis=dict(title="x (µm)", constrain="domain"), yaxis=dict(title="y (µm)", scaleanchor="x", constrain="domain"))
    field.update_xaxes(showgrid=False, zeroline=False)
    field.update_yaxes(showgrid=False, zeroline=False)
    profile = go.Figure()
    if cavity is None or isinstance(cavity, _BiasStudy):
        if quantity == "Temperature":
            column = len(x) // 2
            field.add_vline(x=x[column], line_dash="dot", line_color="#f0f7ff", line_width=1, opacity=0.55)
            profile.add_scatter(x=y, y=image[:, column], mode="lines", line=dict(color="#5846cf", width=2))
            profile.update_layout(xaxis_title="y (µm)", yaxis_title=unit)
            title = f"Vertical cut   ·   x = {x[column]:.3g} µm"
        else:
            row = np.nanargmax(abs(image)) // len(x)
            field.add_hline(y=y[row], line_dash="dot", line_color="#f0f7ff", line_width=1, opacity=0.55)
            profile.add_scatter(x=x, y=image[row], mode="lines", line=dict(color="#5846cf", width=2), fill="tozeroy", fillcolor="rgba(95,75,220,.10)")
            profile.update_layout(xaxis_title="x (µm)", yaxis_title=unit)
            title = f"Horizontal cut   ·   y = {y[row]:.3g} µm"
    else:
        lengths, transmission, reflection, mismatch = cavity
        for trace, label, color in ((transmission, "Transmission", "#5643d6"), (reflection, "Reflection", "#098578")):
            profile.add_scatter(x=lengths, y=trace[:, number], name=label, mode="lines", line=dict(color=color))
        profile.update_layout(xaxis_title="Cavity length (µm)", yaxis_title="Power fraction", legend=dict(orientation="h", y=1.28))
        title = f"Port mode {number + 1}   ·   EME mismatch {mismatch:.1e}"
    profile.update_layout(template="plotly_white", margin=dict(t=10, l=58, r=18, b=44), font=dict(size=11, color="#56647e"))
    return field, profile, title


def create_app():
    """Create a Dash app for interactive local vector and cavity studies.

    Returns
    -------
    dash.Dash
        Unstarted application. Requires the optional gui dependencies.
    """
    from dash import Dash, Input, Output, State, dcc, html, no_update

    app = Dash(__name__, title="OptiFEM · Mode studio", update_title=None)
    app.index_string = app.index_string.replace(
        "</head>",
        """<style>
    *{box-sizing:border-box}body{margin:0;background:#f2f5fa;color:#192443;font:14px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
    header, .row, .tools, .brand{display:flex;align-items:center;gap:14px}header,.row{justify-content:space-between}
    header{background:white;border-bottom:1px solid #dfe4ef;padding:16px 3%}.brand{font-weight:750;font-size:21px;letter-spacing:-.7px}.brand span{color:#66728b;font-size:15px;letter-spacing:0;font-weight:450;border-left:1px solid #dfe4ef;padding-left:16px}
    .logo{width:34px;height:34px;border-radius:10px;background:repeating-radial-gradient(ellipse at 50% 77%,#6354dc 0 3px,#d1cdff 4px 5px);border:4px solid #6354dc}
    button{font:inherit;font-weight:600;background:white;color:#4537ba;border:1px solid #d6daeb;border-radius:9px;padding:10px 16px;cursor:pointer}button:hover{background:#f2efff}button:disabled{opacity:.6;cursor:progress}
    main{max-width:1550px;margin:24px auto;display:grid;grid-template-columns:282px minmax(0,1fr) 236px;gap:18px;padding:0 2.5%;align-items:start}
    section,aside{background:white;border:1px solid #dde3ee;box-shadow:0 3px 8px #1f285805;border-radius:15px;min-width:0;padding:19px}
    h2,h3,p{margin:0}h2{font-size:17px;letter-spacing:-.3px}h3{font-size:14px}p{line-height:1.55;color:#64718b;font-size:13px}
    .caption{font-size:11px;text-transform:uppercase;letter-spacing:1.35px;font-weight:700;color:#687690;margin:21px 0 10px}
    .params{display:grid;grid-template-columns:1fr 1fr;gap:13px 10px;margin:14px 0}label{color:#505e78;font-size:12px;font-weight:500;line-height:1.7}
    .params .dash-input-stepper{display:none!important}.params .dash-input-container{display:flex!important;min-width:0;width:100%;margin-top:3px;border-radius:8px;background:#fafbfe}
    .params input[type=number]{flex:1;min-width:0;text-align:left!important;padding:7px!important;font-variant-numeric:tabular-nums}
    input[type=number]{display:block;width:100%;margin-top:3px;border:1px solid #d7ddeb;border-radius:8px;padding:9px;font:inherit;font-size:14px;color:#192443;background:#fafbfe}
    input{accent-color:#5947d6}input:focus{outline:2px solid #a69af9}#run{margin-top:18px;background:#5745d5;border:0;color:white;width:100%;padding:13px}#run:hover{background:#4633bc}
    #error{font-size:13px;color:#ac3333;line-height:1.5;margin-top:8px}.stage{min-width:0;display:grid;grid-template-columns:minmax(0,1fr);gap:16px}.tools{gap:9px;flex-wrap:wrap;margin:15px 0}
    #field{height:clamp(310px,39vh,540px);overflow:hidden;border-radius:10px;background:#0c1330}#profile{height:200px;margin-top:8px}
    #overlays{margin-left:auto;display:flex;gap:8px}#select-mode label{display:flex;align-items:center;padding:11px 8px;border:1px solid #e3e7f0;margin-bottom:8px;border-radius:9px;cursor:pointer;gap:7px;font-size:13px;font-variant-numeric:tabular-nums}
    #select-mode label:has(input:checked){border-color:#978ae9;color:#4633bc;background:#f4f2ff;font-weight:650}
    .metric{border-top:1px solid #edf0f6;padding:14px 0}.metric b{display:block;font-size:20px;letter-spacing:-.45px;margin-top:5px;font-weight:600;font-variant-numeric:tabular-nums}
    .pill{color:#087364;background:#e6f7f2;border-radius:30px;font-size:12px;font-weight:600;padding:6px 10px}
    @media(max-width:1100px){main{grid-template-columns:260px minmax(0,1fr)}aside{grid-column:1/-1}#metrics,#select-mode{display:flex;flex-wrap:wrap;gap:16px}.metric{flex:1;min-width:120px}}
    @media(max-width:720px){main{display:flex;flex-direction:column;margin:12px auto;gap:12px}main>*{width:100%}section,aside{padding:14px}.params{grid-template-columns:repeat(3,minmax(0,1fr))}.brand span{display:none}.tools{gap:5px}#overlays{margin:0}#field{height:310px}#run{margin-top:12px}}
    </style></head>""",
    )
    keys = ("width", "height", "gap", "core", "cladding", "target", "resolution", "count")
    initial = next(iter(_PRESETS))
    fields = [html.Label([html.Span(label, id=key + "-label"), dcc.Input(id=key, type="number", value=value, step="any")], id=key + "-box") for key, label, value in zip(keys, _LABELS, _PRESETS[initial])]
    header = html.Header([html.Div([html.Div(className="logo"), "OptiFEM", html.Span("Mode studio")], className="brand"), html.Button("↓  Export CSV", id="export")])
    controls = html.Section(
        [
            html.H2("Simulation"),
            html.Div("Cross section", className="caption"),
            dcc.Dropdown(list(_PRESETS), initial, id="preset", clearable=False, searchable=False),
            html.Div(fields[:5] + [html.Label(["Wavelength · nm", dcc.Input(id="wavelength", type="number", value=1550)])], className="params"),
            html.Div("Maxwell solver", className="caption"),
            html.Div(fields[5:] + [html.Label(["Field order", dcc.Dropdown([1, 2], 2, id="order", clearable=False, searchable=False)])], className="params"),
            html.Label("Symmetry", htmlFor="symmetry"),
            dcc.Dropdown(["Full domain", "Ex parity", "Ey parity", "C4 · m = 1"], "Full domain", id="symmetry", clearable=False, searchable=False),
            html.Button("▶　Solve modes", id="run"),
            html.Div(id="error", role="alert"),
            html.P("Dimensions in µm. Outer walls are perfect electric conductors.", style={"marginTop": "10px"}),
        ]
    )
    stage = html.Div(
        [
            html.Section(
                [
                    html.Div([html.H2(id="heading"), html.Span("Local FEM", className="pill")], className="row"),
                    html.Div(
                        [
                            dcc.Dropdown(list(_FIELDS), "Intensity", clearable=False, searchable=False, id="quantity", style={"width": "156px"}),
                            dcc.Dropdown(["Magnitude", "Real", "Imaginary", "Phase"], "Magnitude", id="part", clearable=False, searchable=False, style={"width": "135px"}),
                            dcc.Checklist(["Mesh", "Log"], [], id="overlays", inline=True),
                        ],
                        className="tools",
                    ),
                    dcc.Loading(dcc.Graph(id="field", style={"height": "clamp(310px,42vh,540px)"}, responsive=True, config={"displaylogo": False, "responsive": True}), color="#8475ec"),
                ]
            ),
            html.Section([html.H3(id="cut-title"), dcc.Graph(id="profile", style={"height": "200px"}, responsive=True, config={"displayModeBar": False, "responsive": True})]),
        ],
        className="stage",
    )
    results = html.Aside([html.H2("Mode explorer"), html.Div("Mode　 /　 Re(n eff)", className="caption"), dcc.RadioItems(id="select-mode"), html.Div("Selected mode", className="caption"), html.Div(id="metrics"), html.P(id="status")])
    app.layout = html.Div([header, html.Main([controls, stage, results]), dcc.Store(id="case"), dcc.Download(id="download")])

    @app.callback([Output(key, "value") for key in keys] + [Output(key + "-label", "children") for key in keys[:5]] + [Output("gap-box", "style"), Output("symmetry", "value")], Input("preset", "value"), prevent_initial_call=True)
    def preset_changed(preset):
        """Load a geometry with suitable dimensions, units and shift."""
        labels = list(_LABELS[:5])
        if preset == "Step-index fiber":
            labels[:2] = ["Core radius · µm", "Outer radius · µm"]
        elif preset in ("Heated strip", "Pockels strip"):
            labels[2] = "Bias · V"
        elif preset == "EME cavity":
            labels[2:] = ["Length · µm", "Cavity index", "Port index"]
        return [*_PRESETS[preset], *labels, {"display": "none"} if preset in ("Step-index fiber", "Silicon strip") else {}, "Full domain"]

    inputs = ("preset", *keys, "wavelength", "order", "symmetry")

    @app.callback(
        Output("case", "data"),
        Output("select-mode", "options"),
        Output("select-mode", "value"),
        Output("error", "children"),
        Output("quantity", "options"),
        Output("quantity", "value"),
        Input("run", "n_clicks"),
        *[State(key, "value") for key in inputs],
        running=[(Output("run", "disabled"), True, False), (Output("run", "children"), "Solving…", "▶　Solve modes")],
    )
    def solve(clicks, *values):
        """Commit a successful solve and retain the last result after invalid edits."""
        settings = dict(zip(inputs, values))
        try:
            modes, study = _simulate(**settings)
            _raster(space=modes.space)
        except (ValueError, TypeError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
            return no_update, no_update, no_update, f"{error} Showing the last successful solve.", no_update, no_update
        quantities = list(_FIELDS)
        if isinstance(study, _BiasStudy):
            quantities = [*study.fields, *quantities]
        initial_quantity = {"Heated strip": "Temperature", "Pockels strip": "Electric field"}.get(settings["preset"], "Intensity")
        return settings, [{"label": f"{i + 1:02d}　　 {index.real:.7f}", "value": i} for i, index in enumerate(modes.effective_indices)], 0, "", quantities, initial_quantity

    @app.callback(
        Output("field", "figure"),
        Output("profile", "figure"),
        Output("cut-title", "children"),
        Output("metrics", "children"),
        Output("heading", "children"),
        Output("status", "children"),
        Input("case", "data"),
        Input("select-mode", "value"),
        Input("quantity", "value"),
        Input("part", "value"),
        Input("overlays", "value"),
    )
    def inspect(settings, number, quantity, part, overlays):
        """Render the selected solved mode and its physical diagnostics."""
        if settings is None or number is None:
            return (no_update,) * 6
        modes, cavity = _simulate(**settings)
        field, profile, title = _figures(modes=modes, cavity=cavity, number=number, quantity=quantity, part=part, overlays=overlays)
        rows = [("Effective index", f"{modes.effective_indices[number].real:.7f}"), ("Effective area", f"{modes.effective_area[number] * 1e12:.4g} µm²"), ("Relative residual", f"{modes.residuals[number]:.2e}"), ("Triangles", f"{len(modes.space.cells):,}")]
        if isinstance(cavity, _BiasStudy):
            rows[1:1] = [("Δ effective index", f"{cavity.shift[number]:+.4g}"), *cavity.metrics]
        elif cavity is not None:
            rows.insert(1, ("EME transmission", f"{cavity[1][-1, number]:.2%}"))
        metrics = [html.Div([html.P(name), html.B(value)], className="metric") for name, value in rows]
        info = f"Illustrative material data · {settings['gap']} V bias" if isinstance(cavity, _BiasStudy) else settings["symmetry"] + " · Integrals cover the displayed domain."
        return field, profile, title, metrics, settings["preset"] + f"  ·  {settings['wavelength']} nm", info

    @app.callback(Output("part", "disabled"), Input("quantity", "value"))
    def representation(quantity):
        """Components have complex phase while intensity and flux are real."""
        return quantity not in _FIELDS[2:]

    @app.callback(Output("download", "data"), Input("export", "n_clicks"), State("case", "data"), prevent_initial_call=True)
    def export(clicks, settings):
        """Download numeric mode data or cavity spectra from the displayed solve."""
        if not settings:
            return no_update
        modes, cavity = _simulate(**settings)
        if isinstance(cavity, _BiasStudy):
            rows = ["mode,wavelength_m,bias_V,n_real,delta_n_real,effective_area_m2,residual"] + [
                f"{i + 1},{modes.wavelength},{settings['gap']},{index.real},{cavity.shift[i]},{area},{residual}" for i, (index, area, residual) in enumerate(zip(modes.effective_indices, modes.effective_area, modes.residuals))
            ]
        elif cavity is not None:
            lengths, transmission, reflection, _ = cavity
            rows = ["length_um,port_mode,transmission,reflection"] + [f"{length},{i + 1},{t},{r}" for length, ts, rs in zip(lengths, transmission, reflection) for i, (t, r) in enumerate(zip(ts, rs))]
        else:
            rows = ["mode,wavelength_m,n_real,n_imag,effective_area_m2,residual"] + [f"{i + 1},{modes.wavelength},{index.real},{index.imag},{area},{residual}" for i, (index, area, residual) in enumerate(zip(modes.effective_indices, modes.effective_area, modes.residuals))]
        return dict(content="\n".join(rows), filename="optifem.csv")

    return app


def main() -> None:
    """Launch the local mode studio using the installed command or module."""
    parser = argparse.ArgumentParser(description="Launch the OptiFEM mode studio on localhost.")
    parser.add_argument("--port", type=int, default=8050, help="Local port (default 8050)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535")
    try:
        app = create_app()
    except ModuleNotFoundError as error:
        if error.name not in ("dash", "plotly"):
            raise
        parser.error('Install the GUI with python -m pip install "OptiFEM[gui]"')
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
