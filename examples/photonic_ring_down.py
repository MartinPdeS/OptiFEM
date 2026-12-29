"""Switch off one resonant input and follow the optical cavity ring-down."""

import numpy as np
import OptiFEM as fem

carrier = 193.4e12  # Hz
linewidth = 20e9  # Hz
frequency = carrier + np.linspace(-500e9, 500e9, 201)
response = (frequency - carrier) / (frequency - carrier + 0.5j * linewidth)
circuit = fem.fit_circuit(frequency=frequency, scattering=response[:, None, None], count=1)
time = np.arange(501) * 0.5e-12  # s
drive = np.zeros((len(time), 1), complex)
drive[:300, 0] = np.sqrt(1e-3)  # sqrt(W)
waves, state = circuit.transient(time=time, incident=drive, carrier=carrier)
power = abs(waves[:, 0]) ** 2
print("Loaded Q", circuit.quality)
print("Time (ps), output power (mW)")
print(np.column_stack((time[::50] * 1e12, power[::50] * 1e3)))
