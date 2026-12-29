"""
Compare two paths to the same transmitted field
===============================================

Drive a rectangular air-filled guide along +z. Compare fixed and flexible
GMRES on identical tetrahedra. Each marker is a fresh evaluation of the
relative residual against the original matrix at a restart or at exit.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/maxwell_restarts.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem
from OptiFEM.plotting import grid_figure

mesh = fem.box_mesh(size=(300e-9, 250e-9, 1e-6), shape=(4, 4, 13))
wavelength = 1e-6  # m
restart = 16
tolerance = 1e-8
reference = fem.solve_maxwell_3d(mesh=mesh, wavelength=wavelength, solver="direct")
gallery_figure = go.Figure()
for solver, label, color, marker in [("iterative", "GMRES", "#155987", "circle"), ("fgmres", "Flexible GMRES", "#cf531c", "diamond")]:
    result = fem.solve_maxwell_3d(mesh=mesh, wavelength=wavelength, solver=solver, restart=restart, rtol=tolerance)
    steps = np.minimum(np.arange(len(result.residual_history)) * restart, result.iterations)
    print(label, result.iterations, "steps, absolute transmission amplitude difference", abs(result.s21 - reference.s21))
    np.testing.assert_allclose(result.s21, reference.s21, rtol=0, atol=1e-6)
    gallery_figure.add_trace(go.Scatter(x=steps, y=result.residual_history, name=label, mode="lines+markers", line=dict(color=color, width=3), marker=dict(symbol=marker, size=8)))

gallery_figure.add_hline(y=tolerance, line_dash="dot", line_color="#627485")
gallery_figure.add_annotation(x=0.2, xref="paper", y=np.log10(tolerance), yshift=15, text="Tolerance 10⁻⁸", showarrow=False)
gallery_figure.update_layout(template="plotly_white", xaxis_title="Arnoldi iterations", yaxis=dict(type="log", exponentformat="power", dtick=2, title="Relative residual ‖b − Ax‖ / ‖b‖"), legend=dict(orientation="h", y=1.15), margin=dict(l=85, r=22, t=55, b=55))
gallery_figure

# %%
# Flexible GMRES stores an extra basis and uses a second patch correction
# per step. Iteration count alone cannot predict runtime. The comparison
# with LU isolates solver error on this mesh and says nothing about mesh error.

# %%
# Finite-element grid
# -------------------
#
# Rotate the box or choose Cutaway to expose whole tetrahedron faces.

mesh_view = grid_figure(space=mesh, horizontal=True)
mesh_view
