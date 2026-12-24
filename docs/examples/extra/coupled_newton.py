"""
Compare nonlinear heater iterations
===================================

A 10 V bias drives a resistor with R = 1 + 0.02 ΔT ohms.
A thermal conductance of 1 W/K closes the loop. Compare Newton and
segregated updates with the positive root of the heat balance. Each
marker shows the worst field defect divided by its tolerance.

Increase the resistance slope and compare the two iteration counts at the same tolerance.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/coupled_newton.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem

heater = fem.CoupledSystem(responses={"power": lambda fields, *args: 100 / (1 + 0.02 * fields["rise"]), "rise": lambda fields, *args: fields["power"]})
gallery_figure = go.Figure()
for method in ("newton", "segregated"):
    result = heater.solve(initial={"power": 0, "rise": 0}, method=method, rtol=1e-8)
    np.testing.assert_allclose(result.fields["rise"], 50, rtol=1e-7)
    defects = [max(sample.values()) for sample in result.history]
    gallery_figure.add_scatter(x=np.arange(1, len(defects) + 1), y=defects, name=method, mode="lines+markers")
gallery_figure.add_hline(y=1, line_dash="dot")
gallery_figure.update_yaxes(type="log")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Iteration", yaxis_title="Scaled defect", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure
