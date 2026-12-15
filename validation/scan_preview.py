"""Generate an interactive cross-section and probe response with optional Plotly."""

from pathlib import Path
import runpy
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

scan = runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "source_scan.py"))
positions = scan["positions"] * 1e3
points = scan["space"].points
plane = points[:, 1] == scan["size"][1] / 2
x = np.unique(points[:, 0]) * 1e3
depth = np.unique(points[:, 2]) * 1e3
profiles = scan["fluence"][plane].reshape(len(x), len(depth), -1).transpose(2, 1, 0)
response = scan["fluence"][scan["probe"]]
probe_x, probe_depth = points[scan["probe"], [0, 2]] * 1e3

figure = make_subplots(
    rows=1,
    cols=2,
    column_widths=[0.6, 0.4],
    horizontal_spacing=0.11,
    subplot_titles=("Fluence rate at y = 2 mm", "Response at the bottom probe"),
)
for index, position in enumerate(positions):
    figure.add_trace(
        go.Heatmap(
            x=x,
            y=depth,
            z=np.log10(profiles[index]),
            customdata=profiles[index],
            zmin=np.log10(profiles.min()),
            zmax=np.log10(profiles.max()),
            colorscale="Inferno",
            zsmooth="best",
            colorbar=dict(
                orientation="h",
                x=0.26,
                y=-0.26,
                yanchor="top",
                len=0.51,
                thickness=10,
                tickvals=[-2, -1, 0, 1, 2],
                ticktext=["0.01", "0.1", "1", "10", "100"],
                title=dict(text="Fluence rate (W/m²)", side="top"),
            ),
            visible=index == 0,
            hovertemplate="x = %{x:.2f} mm<br>Depth = %{y:.2f} mm<br>Fluence rate = %{customdata:.3g} W/m²<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=[position],
            y=[0],
            mode="markers",
            marker=dict(
                color="#04d6dd",
                size=15,
                symbol="triangle-down",
                line=dict(width=1, color="#09384c"),
            ),
            cliponaxis=False,
            visible=index == 0,
            hovertemplate="Source x = %{x:.1f} mm<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=[position],
            y=[response[index]],
            mode="markers+text",
            text=[f"{response[index]:.3g} W/m²"],
            textposition="top center",
            marker=dict(color="#057d78", size=13),
            visible=index == 0,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
figure.add_trace(
    go.Scatter(
        x=[probe_x],
        y=[probe_depth],
        mode="markers",
        marker=dict(symbol="diamond", size=13, color="#fff", line=dict(width=2, color="#163047")),
        cliponaxis=False,
        hovertemplate="Probe at x = 2 mm<extra></extra>",
    ),
    row=1,
    col=1,
)
figure.add_trace(
    go.Scatter(
        x=positions,
        y=response,
        mode="lines+markers",
        marker=dict(size=5),
        line=dict(color="#2f8c88", width=2),
        hovertemplate="Source x = %{x:.1f} mm<br>Probe = %{y:.3g} W/m²<extra></extra>",
    ),
    row=1,
    col=2,
)
figure.update_xaxes(title_text="x (mm)", range=[0, 8], row=1, col=1)
figure.update_yaxes(title_text="Depth (mm)", range=[3, 0], row=1, col=1)
figure.update_xaxes(title_text="Source position (mm)", range=[-0.4, 8.4], row=1, col=2)
figure.update_yaxes(title_text="Fluence rate (W/m²)", range=[0, 1.24 * response.max()], row=1, col=2)
steps = [
    dict(
        label=f"{position:g}",
        method="restyle",
        args=[
            {"visible": [trace // 3 == index for trace in range(3 * len(positions))]},
            list(range(3 * len(positions))),
        ],
    )
    for index, position in enumerate(positions)
]
figure.update_layout(
    template="plotly_white",
    title=dict(text="OptiFEM  /  Scanning a diffuse source", x=0.05),
    font=dict(family="Arial, sans-serif", color="#163047", size=14),
    margin=dict(t=115, l=80, r=55, b=240),
    height=630,
    showlegend=False,
    sliders=[
        dict(
            active=0,
            currentvalue=dict(prefix="Source x = ", suffix=" mm"),
            steps=steps,
            y=-0.62,
            pad=dict(t=10),
        )
    ],
)
figure.update_annotations(yshift=16)
figure.write_html("optifem-scan.html", config={"displaylogo": False})
