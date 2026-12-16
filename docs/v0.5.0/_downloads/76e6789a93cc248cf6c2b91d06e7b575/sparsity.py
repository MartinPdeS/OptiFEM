"""
See which nodes share a matrix entry
=====================================

Compare the mass matrices of linear and quadratic tetrahedra on the
same corner grid. An edge midpoint adds a degree of freedom shared by
all tetrahedra meeting that edge.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/sparsity.png'

import matplotlib.pyplot as plt
import numpy as np
from OptiFEM import box_mesh
import plotly.graph_objects as go

size = (1e-3, 1e-3, 1e-3)  # m
matrices = []
for order in (1, 2):
    space = box_mesh(size=size, shape=(3, 3, 3), order=order)
    mass = space.mass()
    np.testing.assert_allclose(mass.sum(), np.prod(size), rtol=1e-12, atol=0)
    print(f"P{order} mean stored entries per row = {mass.nnz / mass.shape[0]:.1f}")
    matrices.append(mass)

# %%
# Dense conversion is practical here because the larger matrix has only
# 125 rows. Keep production matrices sparse. Each dot marks a nonzero
# entry, regardless of magnitude or sign.
figure, axes = plt.subplots(1, 2, figsize=(8, 4.4), layout="constrained")
for order, (axis, matrix) in enumerate(zip(axes, matrices), start=1):
    axis.spy(matrix.toarray(), markersize=4 if order == 1 else 1.4, color="#106e77", origin="lower")
    axis.set(xlabel="Column", ylabel="Row", title=f"P{order} · {matrix.shape[0]} nodes")
plt.show()

# %%
# Zoom in to inspect the nonzero pattern of the quadratic mass matrix.
gallery_figure = go.Figure(
    go.Heatmap(
        z=(matrices[1].toarray() != 0).astype(int),
        colorscale="Viridis",
        showscale=False,
        hovertemplate="Row %{y}, column %{x}<br>Nonzero = %{z}<extra></extra>",
    )
)
gallery_figure.update_layout(
    template="plotly_dark",
    margin=dict(l=0, r=0, t=0, b=0),
    paper_bgcolor="#08152b",
    xaxis=dict(visible=False, constrain="domain"),
    yaxis=dict(visible=False, scaleanchor="x", constrain="domain"),
)
gallery_figure
