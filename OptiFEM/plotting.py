"""Optional Plotly views of optical finite element meshes."""

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike
from .space import FunctionSpace


def _vertex_markers(*, points: np.ndarray, faces: np.ndarray, width: float, maximum: float) -> tuple[np.ndarray, dict]:
    """Scale corner markers by the shortest incident edge in the displayed domain."""
    corners = faces[:, :3]
    vertices = np.unique(corners)
    lengths = np.linalg.norm(points[corners] - points[np.roll(corners, -1, axis=1)], axis=2)
    shortest = np.full(len(points), np.inf)
    np.minimum.at(shortest, corners, np.minimum(lengths, np.roll(lengths, 1, axis=1)))
    # Fine elements near an interface should remain distinguishable.
    size = maximum * np.clip(16 * shortest[vertices] / width, 0.35, 1)
    return vertices, dict(size=size, color="#ecffff", line=dict(color="#06223e", width=1))


def mesh_figure(
    *,
    space: FunctionSpace,
    values: ArrayLike | None = None,
    label: str = "Value",
    colorscale: str = "Inferno",
    show_edges: bool = True,
    horizontal: bool = False,
    show_vertices: bool | None = None,
) -> go.Figure:
    """Display a triangular cross-section or the exterior of a tetrahedral mesh.

    Parameters
    ----------
    space : FunctionSpace
        Mesh in metres. Coordinates display in µm for 2D and mm for 3D.
    values : array_like of shape (nodes,), optional
        Real nodal values. Quadratic faces are split at the edge nodes
        and shaded with linear interpolation on each subtriangle.
    label : str
        Quantity and units for the hover readout.
    colorscale : str
        Plotly color scale for the nodal values.
    show_edges : bool
        Outline the original mesh faces.
    horizontal : bool
        Orient the depth axis of a 3D slab horizontally.
    show_vertices : bool, optional
        Mark triangle corners once per shared vertex. Defaults to
        ``show_edges``. Quadratic edge nodes remain unmarked.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure. Requires the optional Plotly dependency.
    """
    planar = space.points.shape[1] == 2
    faces = space.cells if planar else space.boundary_facets
    points = space.points * (1e6 if planar else 1e3)
    unit = "µm" if planar else "mm"
    if planar:
        points = np.column_stack((points, np.zeros(len(points))))
    elif horizontal:
        points = points[:, [2, 0, 1]]
    triangles = faces
    if faces.shape[1] == 6:
        triangles = faces[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]].reshape(-1, 3)
    x, y, z = points.T
    i, j, k = triangles.T
    axes = "zxy" if horizontal and not planar else "xyz"
    hover = "<br>".join(f"{name} = %{{{key}:.3g}} {unit}" for name, key in zip(axes, "xy" if planar else "xyz"))
    surface = go.Mesh3d(
        x=x,
        y=y,
        z=z,
        i=i,
        j=j,
        k=k,
        color="#087eaa",
        showscale=False,
        lighting=dict(ambient=0.78, diffuse=0.6, specular=0, fresnel=0),
        flatshading=True,
    )
    if values is not None:
        field = np.asarray(values)
        if field.shape != (len(points),) or not np.isrealobj(field) or not np.isfinite(field).all():
            raise ValueError("Expected one finite real value per mesh node")
        surface.update(intensity=field, colorscale=colorscale, customdata=field)
        hover += f"<br>{label} = %{{customdata:.4g}}"
    surface.hovertemplate = hover + "<extra></extra>"
    figure = go.Figure(surface)
    if show_vertices is None:
        show_vertices = show_edges
    if show_edges or show_vertices:
        # Separate the overlay from the filled faces in the depth buffer.
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        overlay = points + 0.005 * (points - center)
    if show_edges:
        # Keep curved quadratic edges and draw each shared segment once.
        ring = faces[:, [0, 3, 1, 4, 2, 5]] if faces.shape[1] == 6 else faces
        pairs = np.stack((ring, np.roll(ring, -1, axis=1)), axis=-1).reshape(-1, 2)
        edges = np.unique(np.sort(pairs, axis=1), axis=0)
        lines = np.full((len(edges), 3, 3), np.nan)
        lines[:, :2] = overlay[edges]
        x, y, z = lines.reshape(-1, 3).T
        figure.add_scatter3d(
            x=x,
            y=y,
            z=z,
            mode="lines",
            line=dict(color="#b9efff" if values is None else "#7da5c4", width=1.8 if values is None else 1.1),
            hoverinfo="skip",
        )
    if show_vertices:
        vertices, marker = _vertex_markers(points=points, faces=faces, width=np.ptp(points, axis=0).max(), maximum=7.0)
        x, y, z = overlay[vertices].T
        figure.add_scatter3d(x=x, y=y, z=z, mode="markers", marker=marker, hoverinfo="skip")
    eye = dict(x=0.85, y=-1.65, z=1.05) if horizontal else dict(x=-0.68, y=-1.7, z=-1.48)
    if planar:
        eye = dict(x=0, y=0, z=1.6)
    span = np.ptp(points, axis=0)
    # A common scale preserves aspect ratios, including thin slabs.
    ratios = span / np.max(span / [1.95, 1.15, 1.15])
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#08152b",
        showlegend=False,
        margin=dict(l=0, r=0, t=0, b=0),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="manual",
            aspectratio=dict(x=ratios[0], y=ratios[1], z=ratios[2] if not planar else 0.01),
            camera=dict(
                eye=eye,
                projection=dict(type="orthographic"),
                up=dict(x=0, y=1, z=0) if planar else dict(x=0, y=0, z=1),
            ),
        ),
    )
    return figure


def mode_figure(*, space: FunctionSpace, field: ArrayLike, radius: float, signed: bool = False, show_edges: bool = False, show_vertices: bool | None = None) -> go.Figure:
    """Map a scalar fiber mode near the core on a regular grid.

    Parameters
    ----------
    space : FunctionSpace
        Two-dimensional fiber cross-section.
    field : array_like of shape (nodes,)
        Real scalar modal amplitudes.
    radius : float
        Core radius in metres.
    signed : bool
        Display signed amplitude instead of intensity.
    show_edges : bool
        Overlay the triangular mesh.
    show_vertices : bool, optional
        Mark triangle corners once per shared vertex. Defaults to
        ``show_edges``. Quadratic edge nodes remain unmarked.

    Returns
    -------
    plotly.graph_objects.Figure
        Peak-normalized field or intensity with coordinates in µm.
    """
    x = np.linspace(-2.8, 2.8, 445) * radius
    y = np.linspace(-1.6, 1.6, 255) * radius
    values = space.sample_grid(values=field, x=x, y=y)
    values /= np.nanmax(np.abs(values))
    quantity = "Amplitude" if signed else "Intensity"
    figure = go.Figure(
        go.Heatmap(
            x=x * 1e6,
            y=y * 1e6,
            z=values if signed else values**2,
            zmin=-1 if signed else 0,
            zmax=1,
            colorscale="RdBu_r" if signed else "Inferno",
            showscale=False,
            hovertemplate="x = %{x:.2f} µm<br>y = %{y:.2f} µm<br>" + quantity + " = %{z:.3f}<extra></extra>",
        )
    )
    if show_edges:
        faces = space.cells[:, [0, 3, 1, 4, 2, 5, 0]] if space.cells.shape[1] == 6 else space.cells[:, [0, 1, 2, 0]]
        lines = np.full((len(faces), faces.shape[1] + 1, 2), np.nan)
        lines[:, :-1] = space.points[faces] * 1e6
        u, v = lines.reshape(-1, 2).T
        figure.add_scatter(x=u, y=v, mode="lines", line=dict(color="#81e6ff", width=0.6), opacity=0.48, hoverinfo="skip")
    if show_vertices is None:
        show_vertices = show_edges
    if show_vertices:
        vertices, marker = _vertex_markers(points=space.points, faces=space.cells, width=np.ptp(x), maximum=7.0)
        u, v = space.points[vertices].T * 1e6
        figure.add_scatter(x=u, y=v, mode="markers", marker=marker, hoverinfo="skip")
    radius_um = radius * 1e6
    figure.add_shape(
        type="circle",
        x0=-radius_um,
        x1=radius_um,
        y0=-radius_um,
        y1=radius_um,
        line=dict(color="#506689" if signed else "white", dash="dash", width=1.5),
    )
    figure.update_layout(
        template="plotly_dark",
        margin=dict(l=0, r=0, t=0, b=0),
        showlegend=False,
        paper_bgcolor="#08152b",
        plot_bgcolor="#08152b",
        xaxis=dict(visible=False, range=[x[0] * 1e6, x[-1] * 1e6], constrain="domain"),
        yaxis=dict(visible=False, range=[y[0] * 1e6, y[-1] * 1e6], scaleanchor="x", constrain="domain"),
    )
    return figure


def vector_figure(*, modes, component: str = "intensity", mode: int = 0, part: str = "magnitude", show_edges: bool = False, log_scale: bool = False) -> go.Figure:
    """Explore cell fields without averaging across dielectric interfaces.

    Parameters
    ----------
    modes : VectorModes
        Centroid electric and magnetic phasors.
    component : str
        Ex, Ey, Ez, Hx, Hy, Hz, intensity (squared E), poynting (axial
        flux), or polarization (transverse circular Stokes fraction).
    mode : int
        Initial zero-based mode.
    part : str
        magnitude, real, imaginary or phase for phasors.
    show_edges : bool
        Include triangle outlines.
    log_scale : bool
        Plot log10 absolute values with a floor twelve decades below peak.

    Returns
    -------
    plotly.graph_objects.Figure
        Interactive figure with a mode and quantity selector. Includes PML cells.
    """
    components = ("intensity", "poynting", "polarization", "Ex", "Ey", "Ez", "Hx", "Hy", "Hz")
    transforms = {"magnitude": np.abs, "real": np.real, "imaginary": np.imag, "phase": np.angle}
    if component not in components or part not in transforms or isinstance(mode, bool) or not isinstance(mode, (int, np.integer)) or not 0 <= mode < len(modes.effective_indices):
        raise ValueError("Invalid field, representation or mode")
    figure = mesh_figure(space=modes.space, show_edges=show_edges, show_vertices=False)
    buttons = []
    for number, index in enumerate(modes.effective_indices):
        electric = modes.electric[:, :, number]
        magnetic = modes.magnetic[:, :, number]
        transverse = np.sum(abs(electric[:, :2]) ** 2, axis=1)
        fields = {
            "intensity": (np.sum(abs(electric) ** 2, axis=1), "V²/m²"),
            "poynting": (0.5 * (electric[:, 0] * magnetic[:, 1].conj() - electric[:, 1] * magnetic[:, 0].conj()).real, "W/m²"),
            "polarization": (np.divide(2 * (electric[:, 0].conj() * electric[:, 1]).imag, transverse, out=np.zeros_like(transverse), where=transverse > 0), "S₃/S₀"),
        }
        for prefix, field, units in (("E", electric, "V/m"), ("H", magnetic, "A/m")):
            for axis, suffix in enumerate("xyz"):
                fields[prefix + suffix] = (transforms[part](field[:, axis]), "rad" if part == "phase" else units)
        for key, (values, unit) in fields.items():
            label = f"{key} {part}" if key[:1] in ("E", "H") else key
            if log_scale:
                values = np.log10(np.maximum(abs(values), max(np.max(abs(values)) * 1e-12, np.finfo(float).tiny)))
                label = f"log₁₀ |{label}|"
            signed = not log_scale and (key in ("poynting", "polarization") or (key != "intensity" and part != "magnitude"))
            peak = max(float(np.max(abs(values))), np.finfo(float).eps)
            settings = dict(
                intensity=(np.repeat(values, 4) if modes.space.order == 2 else values).tolist(),
                intensitymode="cell",
                showscale=True,
                colorscale="RdBu" if signed else "Inferno",
                cmin=-peak if signed else float(values.min()),
                cmax=peak if signed else float(values.max()),
                colorbar=dict(title=unit),
                hovertemplate="x = %{x:.4g} µm<br>y = %{y:.4g} µm<extra></extra>",
            )
            title = f"Mode {number + 1} · {label} · n_eff = {index:.7g}"
            if number == mode and key == component:
                active = len(buttons)
                figure.data[0].update(**settings)
                figure.update_layout(title_text=title)
            buttons.append(dict(label=f"{number + 1} · {label}", method="update", args=[{name: [value] for name, value in settings.items()}, {"title.text": title}, [0]]))
    figure.update_layout(margin=dict(t=100), updatemenus=[dict(buttons=buttons, active=active, x=0, xanchor="left", y=1.06, yanchor="top", bgcolor="#122944")])
    return figure
