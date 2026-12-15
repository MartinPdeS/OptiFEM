"""Write an interactive comparison of both examples using optional Plotly."""

from pathlib import Path
import runpy
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

examples = Path(__file__).resolve().parents[1] / "examples"
fiber = runpy.run_path(str(examples / "fiber.py"))
slab = runpy.run_path(str(examples / "slab.py"))
figure = make_subplots(
    rows=1,
    cols=2,
    horizontal_spacing=0.13,
    subplot_titles=("LP01 intensity at 1550 nm", "Fluence rate through a 4 mm slab"),
)

field = fiber["fields"][:, 0]
axis = np.linspace(-12, 12, 301)
samples = fiber["space"].sample_grid(values=field / np.max(np.abs(field)), x=axis * 1e-6, y=axis * 1e-6)
figure.add_trace(
    go.Heatmap(
        x=axis,
        y=axis,
        z=samples**2,
        colorscale="Inferno",
        zmin=0,
        zmax=1,
        showscale=False,
        hovertemplate="x = %{x:.2f} µm<br>y = %{y:.2f} µm<br>Normalized intensity = %{z:.4f}<extra></extra>",
    ),
    row=1,
    col=1,
)
radius = fiber["core_radius"] * 1e6
figure.add_shape(type="circle", x0=-radius, y0=-radius, x1=radius, y1=radius, line=dict(color="white", dash="dot", width=1.5), row=1, col=1)
figure.update_xaxes(title_text="x (µm)", constrain="domain", row=1, col=1)
figure.update_yaxes(title_text="y (µm)", scaleanchor="x", scaleratio=1, constrain="domain", row=1, col=1)

depths, groups = np.unique(slab["space"].points[:, 2], return_inverse=True)
means = np.bincount(groups, weights=slab["fluence"]) / np.bincount(groups)
figure.add_trace(
    go.Scatter(
        x=depths * 1e3,
        y=means,
        mode="lines+markers",
        line=dict(color="#057d78", width=3),
        marker=dict(size=6),
        hovertemplate="Depth = %{x:.3f} mm<br>Mean fluence rate = %{y:.2f} W/m²<extra></extra>",
    ),
    row=1,
    col=2,
)
figure.update_xaxes(title_text="Depth (mm)", row=1, col=2)
figure.update_yaxes(title_text="Mean fluence rate (W/m²)", rangemode="tozero", row=1, col=2)
figure.update_layout(
    template="plotly_white",
    title=dict(text="OptiFEM  /  Scalar optical fields", x=0.05),
    font=dict(family="Arial, sans-serif", color="#163047", size=14),
    margin=dict(t=115, l=80, r=55, b=115),
    height=640,
    showlegend=False,
)
figure.add_annotation(text=f"Core boundary shown in white · Effective index {fiber['indices'][0]:.7f}", x=0.22, y=-0.21, xref="paper", yref="paper", xanchor="center", showarrow=False)
figure.add_annotation(text="Mean over nodes at each depth · 1 mW incident power", x=0.78, y=-0.21, xref="paper", yref="paper", xanchor="center", showarrow=False)
figure.write_html("optifem-preview.html", config={"displaylogo": False})
