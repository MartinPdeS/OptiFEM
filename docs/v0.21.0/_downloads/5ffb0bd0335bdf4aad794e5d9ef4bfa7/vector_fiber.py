"""
Resolve the HE11 polarization pair
==================================

A circular step-index fiber supports two fundamental polarizations
with the same propagation constant. Compute both and inspect the
electric intensity of one member, including its longitudinal component.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/vector_fiber.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1550e-9  # m
radius = 4.1e-6  # m
cladding = 1.444023621703261
core = np.hypot(cladding, 0.14)
space = fem.fiber_mesh(core_radius=radius, outer_radius=8 * radius, resolution=7)
outer_vertex = np.linalg.norm(space.points[space.cells], axis=2).max(axis=1)
index = np.where(outer_vertex <= radius * (1 + 1e-12), core, cladding)
pair = fem.solve_vector_modes(space=space, wavelength=wavelength, refractive_index=index, target_index=1.4475, count=2)
print("Effective indices", pair.effective_indices.real)
print("Eigenpair residuals", pair.residuals)
assert np.all((pair.effective_indices.real > cladding) & (pair.effective_indices.real < core))

# %%
# The orientation of either polarization can change across machines.
# Compare the pair of indices with the HE11 reference. The scalar LP01
# calculation uses a different wave equation.
field = pair.electric[:, :, 0]
intensity = np.sum(abs(field) ** 2, axis=1)
fraction = (space.measures @ abs(field[:, 2]) ** 2) / (space.measures @ intensity)
print(f"Longitudinal fraction of integrated |E|² = {fraction:.3%}")

# %%
# Zoom to the central three core radii. The cyan circle marks the
# refractive index step. Every colored face uses its own centroid value.
x, y = space.points.T * 1e6
i, j, k = space.cells.T
angle = np.linspace(0, 2 * np.pi, 201)
limit = 3 * radius * 1e6
axis = dict(visible=False, range=[-limit, limit])
gallery_figure = go.Figure(go.Mesh3d(x=x, y=y, z=np.zeros_like(x), i=i, j=j, k=k, intensity=intensity, intensitymode="cell", colorscale="Inferno", lighting=dict(ambient=1, diffuse=0, specular=0), colorbar=dict(title="|E|² (V²/m²)", thickness=14, len=0.9)))
gallery_figure.add_scatter3d(x=radius * 1e6 * np.cos(angle), y=radius * 1e6 * np.sin(angle), z=np.full_like(angle, 0.01), mode="lines", line=dict(color="#5ce4ff", width=3), hoverinfo="skip", showlegend=False)
gallery_figure.update_layout(
    paper_bgcolor="#ffffff",
    font_color="#163552",
    scene=dict(camera=dict(eye=dict(x=0, y=0, z=1), up=dict(x=0, y=1, z=0), projection=dict(type="orthographic")), aspectmode="manual", aspectratio=dict(x=1.94, y=1.94, z=0.1), xaxis=axis, yaxis=axis, zaxis=dict(visible=False, range=[-1, 1])),
    margin=dict(l=0, r=0, t=0, b=0),
)
gallery_figure

# %%
# Finite-element grid
# -------------------
#
# Zoom in and select Nodes to inspect individual mesh points.

mesh_view = grid_figure(space=space)
mesh_view
