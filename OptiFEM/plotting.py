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


def _edge_lines(*, points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return unique edge coordinates separated by NaNs, including quadratic nodes."""
    ring = faces[:, [0, 3, 1, 4, 2, 5]] if faces.shape[1] == 6 else faces
    pairs = np.stack((ring, np.roll(ring, -1, axis=1)), axis=-1).reshape(-1, 2)
    edges = np.unique(np.sort(pairs, axis=1), axis=0)
    lines = np.full((len(edges), 3, 3), np.nan)
    lines[:, :2] = points[edges]
    return lines.reshape(-1, 3).T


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
        lighting=dict(ambient=1 if planar else 0.88, diffuse=0 if planar else 0.32, specular=0, fresnel=0),
        flatshading=True,
    )
    if values is not None:
        field = np.asarray(values)
        if field.shape != (len(points),) or not np.isrealobj(field) or not np.isfinite(field).all():
            raise ValueError("Expected one finite real value per mesh node")
        surface.update(intensity=field, colorscale=colorscale, customdata=field, showscale=True, colorbar=dict(title=label, thickness=14, len=0.87, outlinewidth=0))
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
        x, y, z = _edge_lines(points=overlay, faces=faces)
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
        eye = dict(x=0, y=0, z=1.0)
    span = np.ptp(points, axis=0)
    # A common scale preserves aspect ratios, including thin slabs.
    ratios = span / np.max(span / ([1.94, 1.52, 1.0] if planar else [1.95, 1.15, 1.15]))
    figure.update_layout(
        template="plotly_white",
        font=dict(family="Arial, sans-serif", color="#163552"),
        paper_bgcolor="#ffffff",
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
            showscale=True,
            colorbar=dict(title="Relative<br>" + quantity.lower(), thickness=13, len=0.9),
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
        template="plotly_white",
        font=dict(family="Arial, sans-serif", color="#163552"),
        margin=dict(l=62, r=15, t=15, b=55),
        showlegend=False,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#08152b",
        xaxis=dict(title="x (µm)", visible=True, range=[x[0] * 1e6, x[-1] * 1e6], constrain="domain"),
        yaxis=dict(title="y (µm)", visible=True, range=[y[0] * 1e6, y[-1] * 1e6], scaleanchor="x", constrain="domain"),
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
                colorbar=dict(title=unit, thickness=14, len=0.9, outlinewidth=0),
                hovertemplate="x = %{x:.4g} µm<br>y = %{y:.4g} µm<extra></extra>",
            )
            index_text = f"{index.real:.7g}" if abs(index.imag) < 1e-12 else f"{index:.7g}"
            title = f"Mode {number + 1} · {label} · n<sub>eff</sub> = {index_text}"
            if number == mode and key == component:
                active = len(buttons)
                figure.data[0].update(**settings)
                figure.update_layout(title_text=title)
            buttons.append(dict(label=f"{number + 1} · {label}", method="update", args=[{name: [value] for name, value in settings.items()}, {"title.text": title}, [0]]))
    figure.update_layout(title=dict(x=0.03, y=0.95, font_size=16), margin=dict(t=85), updatemenus=[dict(buttons=buttons, active=active, x=0.02, xanchor="left", y=1, yanchor="bottom", bgcolor="#f4f9fc", bordercolor="#b7cdd9")])
    return figure


def grid_figure(*, space: FunctionSpace, horizontal: bool = False) -> go.Figure:
    """Inspect the finite-element grid independently of the solution.

    Parameters
    ----------
    space : FunctionSpace
        Triangle or tetrahedron mesh in meters. Display coordinates use
        micrometers for small devices and millimeters for larger samples.
    horizontal : bool
        Place the original z direction along the horizontal display axis
        for a three-dimensional slab.

    Returns
    -------
    plotly.graph_objects.Figure
        A planar grid with optional node markers or a rotatable surface
        with an optional cutaway. Counts always describe the full mesh.

    Notes
    -----
    Quadratic edges are drawn as two segments through the edge node.
    The cutaway hides whole tetrahedra by centroid position. The exposed
    faces are original element boundaries, not a resampled plane.
    """
    planar = space.points.shape[1] == 2
    scale, unit = (1e6, "µm") if np.ptp(space.points, axis=0).max() < 1e-3 else (1e3, "mm")
    points = space.points * scale
    cells = space.cells
    kind = "triangles" if planar else "tetrahedra"
    title = f"{len(cells):,} {kind}  ·  {len(points):,} nodes"
    figure = go.Figure()
    buttons = []
    if planar:
        ring = cells[:, [0, 3, 1, 4, 2, 5]] if space.order == 2 else cells
        segments = np.stack((ring, np.roll(ring, -1, axis=1)), axis=-1).reshape(-1, 2)
        edges, counts = np.unique(np.sort(segments, axis=1), axis=0, return_counts=True)
        for mask, color, width in [(counts > 1, "#387995", 0.85), (counts == 1, "#112e49", 2)]:
            lines = np.full((mask.sum(), 3, 2), np.nan)
            lines[:, :2] = points[edges[mask]]
            x, y = lines.reshape(-1, 2).T
            figure.add_scatter(x=x, y=y, mode="lines", line=dict(width=width, color=color), hoverinfo="skip")
        figure.add_scatter(x=points[:, 0], y=points[:, 1], mode="markers", marker=dict(color="#da572d", size=5), visible=False, hovertemplate="Node %{pointNumber}<br>x = %{x:.4g} " + unit + "<br>y = %{y:.4g} " + unit + "<extra></extra>")
        buttons = [dict(label=label, method="restyle", args=[{"visible": show}, [2]]) for label, show in [("Edges", False), ("Nodes", True)]]
        figure.update_xaxes(title_text=f"x ({unit})", constrain="domain", showgrid=False, zeroline=False)
        figure.update_yaxes(title_text=f"y ({unit})", scaleanchor="x", constrain="domain", showgrid=False, zeroline=False)
    else:
        if horizontal:
            points = points[:, [2, 0, 1]]
        axes = "zxy" if horizontal else "xyz"
        center = (points.min(axis=0) + points.max(axis=0)) / 2
        centroids = points[cells[:, :4]].mean(axis=1)
        keep = (centroids[:, 0] > center[0]) | (centroids[:, 1] > center[1])
        surfaces = [space.boundary_facets]
        if keep.any() and not keep.all():
            # Match by corner IDs. Local indices 4..9 follow edges
            # 01, 12, 20, 03, 13, 23 in OptiFEM's tetrahedral ordering.
            facets = np.array([[0, 1, 2, 4, 5, 6], [0, 1, 3, 4, 8, 7], [0, 2, 3, 6, 9, 7], [1, 2, 3, 5, 9, 8]])
            width = space.boundary_facets.shape[1]
            faces = cells[keep][:, facets[:, :width]].reshape(-1, width)
            _, indices, counts = np.unique(np.sort(faces[:, :3], axis=1), axis=0, return_index=True, return_counts=True)
            surfaces.append(faces[indices[counts == 1]])
        for position, faces in enumerate(surfaces):
            nodes, inverse = np.unique(faces, return_inverse=True)
            faces = inverse.reshape(faces.shape)
            vertices = points[nodes]
            triangles = faces
            if space.order == 2:
                triangles = faces[:, [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]].reshape(-1, 3)
            x, y, z = vertices.T
            i, j, k = triangles.T
            hover = "<br>".join(f"{name} = %{{{key}:.4g}} {unit}" for name, key in zip(axes, "xyz"))
            figure.add_mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, color="#b4e0e5", flatshading=True, lighting=dict(ambient=0.76, diffuse=0.54, specular=0), visible=position == 0, hovertemplate=hover + "<extra></extra>")
            x, y, z = _edge_lines(points=vertices, faces=faces)
            figure.add_scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color="#133e59", width=1.6), visible=position == 0, hoverinfo="skip")
        if len(surfaces) == 2:
            buttons = [dict(label=label, method="restyle", args=[{"visible": [not cut, not cut, cut, cut]}]) for label, cut in [("Exterior", False), ("Cutaway", True)]]
        spans = np.ptp(points, axis=0)
        ratios = spans / np.max(spans / [1.75, 1.15, 1.15])
        labels = {}
        for dimension, (key, name) in enumerate(zip("xyz", axes)):
            ticks = center[dimension] + spans[dimension] * np.array([-0.3, 0, 0.3])
            labels[key + "axis"] = dict(title=f"{name} ({unit})", showbackground=False, tickvals=ticks, tickformat=".3~g", gridcolor="#d6e4ec", zeroline=False)
        figure.update_layout(scene=dict(**labels, aspectmode="manual", aspectratio=dict(zip("xyz", ratios)), camera=dict(eye=dict(x=-0.91, y=-1.78, z=1.11), projection=dict(type="orthographic")), uirevision="grid"))
    figure.update_layout(
        template="plotly_white",
        font=dict(family="Arial, sans-serif", color="#163552"),
        showlegend=False,
        title=dict(text=title, x=0.025, y=0.96, font_size=16),
        margin=dict(l=65 if planar else 20, r=25, t=90, b=55 if planar else 30),
        updatemenus=[dict(type="buttons", direction="right", buttons=buttons, x=0, xanchor="left", y=1, yanchor="bottom", pad=dict(b=10), bordercolor="#b7cdd9", bgcolor="#f4f9fc")] if buttons else [],
    )
    return figure
