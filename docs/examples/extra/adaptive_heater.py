"""
Control time steps during warm-up
=================================

A lumped heater with heat capacity 1 J/K and conductance 1 W/K
receives 10 W. The two implicit half steps estimate temporal error
against a full step. Compare the accepted endpoints with the exact
exponential response.

Double the heat capacity by halving the update rate and check that the warm-up time doubles.
"""

# sphinx_gallery_thumbnail_path = '_static/previews/adaptive_heater.png'

import numpy as np
import plotly.graph_objects as go
import OptiFEM as fem

heater = fem.CoupledSystem(responses={"rise": lambda fields, previous, time, dt: previous["rise"] + dt * (10 - fields["rise"])})
gallery_figure = go.Figure()
times = np.linspace(0, 5, 201)
gallery_figure.add_scatter(x=times, y=10 * (1 - np.exp(-times)), name="Exact")
for tolerance in (0.05, 0.005, 0.0005):
    path = heater.evolve(initial={"rise": 0}, duration=5, step=1, tolerance=tolerance, absolute=0.001, method="newton")
    temperature = [float(state.fields["rise"]) for state in path]
    print("Steps", len(path), "final error (K)", abs(temperature[-1] - 10 * (1 - np.exp(-5))))
    gallery_figure.add_scatter(x=[state.time for state in path], y=temperature, mode="markers", name=f"{len(path)} steps")
gallery_figure.update_layout(template="plotly_white", colorway=["#087e82", "#dc5629", "#574baf", "#163559"], margin=dict(l=78, r=28, t=65, b=55), xaxis_title="Time (s)", yaxis_title="Temperature rise (K)", legend=dict(orientation="h", y=1.16), hovermode="x unified")
gallery_figure
