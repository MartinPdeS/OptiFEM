"""
Locate a hidden heater with two sensors
=======================================

Move a narrow heater across a 6 mm substrate. Store each steady
temperature field on disk and reconstruct the sensor imbalance by
reading just two entries per case. Stop midway and resume the scan.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/sensor_archive.png'

from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.rectangle_mesh(size=(6e-3, 3e-3), shape=(60, 30))
centers = mesh.points[mesh.cells].mean(axis=1) * 1e3  # mm
matrix = mesh.assembly_plan().assemble(diffusion=0.003, reaction=2400)
positions = np.linspace(1, 5, 21)
sensors = [np.argmin(np.linalg.norm(mesh.points * 1e3 - [x, 1.5], axis=1)) for x in (2, 4)]


def heat_field(*, position_mm):
    """Return nodal temperature rise in K for a 100 mW source."""
    distance = centers - [position_mm, 1.5]
    density = np.exp(-np.sum(distance**2, axis=1) / 0.045)
    load = mesh.integral_weights(coefficient=density)
    return matrix.solve(rhs=0.1 * load / load.sum())


with TemporaryDirectory() as folder:
    directory = Path(folder) / "scan"
    scan = fem.SweepDataset.create(directory=directory, cases=[dict(position_mm=float(x)) for x in positions])
    first = scan.run(solve=heat_field, rank=0, ranks=2)
    resumed = fem.SweepDataset(directory=directory)
    remaining = resumed.run(solve=heat_field, jobs=2)
    readings = np.array([resumed[i][sensors] for i in range(len(positions))])
    print("Cases completed before and after restart", first, remaining)
    assert first + remaining == len(positions) and resumed.run(solve=heat_field) == 0
np.testing.assert_allclose(readings[:, 0], readings[::-1, 1], rtol=1e-8)

# %%
# The first pass writes even case IDs. The second fills the gaps.
# Replace the temporary directory with a persistent path to retain the
# archive. Both sensors agree for a centered heater by rotational symmetry.

gallery_figure = go.Figure()
for index, name in enumerate(["Left sensor", "Right sensor"]):
    gallery_figure.add_scatter(x=positions, y=readings[:, index], mode="lines+markers", name=name)
gallery_figure.add_vline(x=3, line_dash="dot", line_color="#728497")
gallery_figure.update_layout(xaxis_title="Heater position (mm)", yaxis_title="Temperature rise (K)", hovermode="x unified")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], legend=dict(orientation="h", y=1.16), margin=dict(l=78, r=38, t=68, b=60))
gallery_figure

# %%
# Finite-element grid
# -------------------

mesh_view = grid_figure(space=mesh)
mesh_view
