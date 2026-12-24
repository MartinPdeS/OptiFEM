"""
Rotate the radiation pattern of a dielectric cube
=================================================

Illuminate a lossy cube along +x. Switch between linear and circular
polarization, then drag the surface to inspect the angular distribution.
The radius is proportional to the square root of the differential
scattering cross section. Color gives the cross section per steradian.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/polarized_cube.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

wavelength = 1.5e-6  # m
box_width = 2e-6  # m
mesh = fem.box_mesh(size=(box_width,) * 3, shape=(10, 10, 10))
centers = mesh.points[mesh.cells].mean(axis=1) - box_width / 2
inside = np.max(abs(centers), axis=1) < box_width / 6
permittivity = np.where(inside, (1.2 + 0.02j) ** 2, 1.0)
angular_order = 32

# %%
# Two mesh intervals on every side form a perfectly matched layer (PML).
# Compare the integrated far field with extinction minus absorption.
# The plot uses a common scale and closes the azimuthal seam. The two
# poles are outside the Gauss quadrature nodes and are left unsampled.

gallery_figure = go.Figure()
buttons = []
labels = ["Linear y", "Circular"]
for position, angle in enumerate([0, 45]):
    result = fem.solve_scattering_3d(
        mesh=mesh,
        wavelength=wavelength,
        permittivity=permittivity,
        pml_depth=2 * box_width / 9,
        angular_order=angular_order,
        ellipticity=angle,
        solver="fgmres",
        rtol=1e-8,
    )
    differential = np.sum(abs(result.amplitude) ** 2, axis=1) * 1e12  # µm²/sr
    imbalance = (result.extinction - result.absorption - result.scattering) / result.scattering
    print(labels[position], "scattering (µm²)", result.scattering * 1e12, "relative imbalance", imbalance)
    np.testing.assert_allclose(result.weights @ differential, 1e12 * result.scattering, rtol=1e-12)

    surface = (result.directions * np.sqrt(differential[:, None])).reshape(angular_order, -1, 3)
    surface = np.concatenate([surface, surface[:, :1]], axis=1)
    color = np.sum(surface**2, axis=2)
    gallery_figure.add_trace(
        go.Surface(
            x=surface[:, :, 0],
            y=surface[:, :, 1],
            z=surface[:, :, 2],
            surfacecolor=color,
            coloraxis="coloraxis",
            visible=position == 0,
            lighting=dict(ambient=0.85, diffuse=0.6, specular=0.08),
            hovertemplate="dσ/dΩ = %{surfacecolor:.5f} µm²/sr<extra></extra>",
        )
    )
    buttons.append(dict(label=labels[position], method="update", args=[dict(visible=[position == 0, position == 1])]))

# Hold the physical scale and viewing angle fixed when switching polarization.
axes = {}
for coordinate in ("x", "y", "z"):
    values = np.stack([trace[coordinate] for trace in gallery_figure.data])
    axes[coordinate + "axis"] = dict(title=coordinate, range=[values.min(), values.max()], showticklabels=False, showbackground=False, showspikes=False)
gallery_figure.update_layout(
    template="plotly_white",
    margin=dict(l=0, r=0, t=45, b=20),
    scene=dict(aspectmode="data", camera=dict(eye=dict(x=0.5, y=-1.17, z=1.56)), uirevision="cube", **axes),
    coloraxis=dict(colorscale="Viridis", cmin=0, cmax=max(np.max(trace.surfacecolor) for trace in gallery_figure.data), colorbar=dict(title="µm²/sr", thickness=14, len=0.82)),
    annotations=[dict(text="Incident wave along +x", x=0.98, y=1.09, xref="paper", yref="paper", xanchor="right", showarrow=False)],
    updatemenus=[dict(type="buttons", direction="right", buttons=buttons, x=0.02, xanchor="left", y=1.11)],
)
gallery_figure

# %%
# This coarse mesh gives about 3.9% relative energy imbalance. Check convergence
# with finer tetrahedra, a thicker absorber and more angular nodes before
# using the absolute cross sections.

# %%
# Finite-element grid
# -------------------
#
# Both polarizations use this box, including its six absorbing layers.
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=mesh)
mesh_view
