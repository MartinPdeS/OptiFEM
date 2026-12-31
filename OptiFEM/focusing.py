"""Three-dimensional focusing, instrument response and bounded flow design."""

import numpy as np
from .core.arrays import _magnitude, _real
from .meshes import box_mesh
from .space import FunctionSpace
from .flowcell import focused_flow, trace_particles, crossing_events


def beam_signal(*, paths, center, waist, weights=1.0) -> np.ndarray:
    """Sample an ideal Gaussian observation volume along tracked paths.

    Parameters
    ----------
    paths : dict
        Trajectories returned by trace_particles.
    center, waist : array_like
        Center and positive 1/e² radii in m along each coordinate.
    weights : float or array_like
        Peak response of each particle in arbitrary units.

    Returns
    -------
    ndarray
        Summed response at each path time. This is a geometric overlap
        measurement without optical scattering or detector electronics.
    """
    center = _magnitude(center, "m")
    waist = _magnitude(waist, "m")
    xyz = paths["positions"]
    center = _real(values=center, name="center")
    radii = _real(values=waist, name="waist")
    amplitudes = np.broadcast_to(_real(values=weights, name="response"), (xyz.shape[1],))
    if center.shape != (xyz.shape[2],) or radii.shape != center.shape or np.any(radii <= 0) or np.any(amplitudes < 0):
        raise ValueError("Check beam dimension, widths and peak responses")
    overlap = np.exp(-2 * np.sum(((xyz - center) / radii) ** 2, axis=2))
    valid = (np.arange(len(xyz))[:, None] >= paths["release"]) & (paths["time"][:, None] <= paths["stop"])
    return (overlap * valid) @ amplitudes


def sheath_study(*, sample_rate, sheath_rates, level=1, diameter=None, temperature=None, seed=0, steps=200) -> dict[str, object]:
    """Run a 300 × 100 × 60 µm rectangular three-inlet water cell.

    Parameters
    ----------
    sample_rate, sheath_rates : float and pair of floats
        Sample and opposed side flow rates in m³/s.
    level : int
        Mesh level from 0 to 3 with localized spacing near the ports.
    diameter, temperature, seed : optional
        Particle diameter in m, Brownian temperature in K and random seed.
    steps : int
        Intervals per tracking window, which scales with nominal flow.

    Returns
    -------
    dict
        Mesh, flow solution, particle paths, first crossings, normalized
        beam response and maximum lateral span at 225 µm. Incomplete
        detections return no span. Geometry and times are SI.
    """
    sample_rate = _magnitude(sample_rate, "m**3/s")
    sheath_rates = _magnitude(sheath_rates, "m**3/s")
    diameter = _magnitude(diameter, "m")
    temperature = _magnitude(temperature, "K")
    if type(level) is not int or level not in (0, 1, 2, 3):
        raise ValueError("Choose mesh level 0, 1, 2 or 3")
    # Keep both ends of each port on mesh planes and concentrate
    # axial resolution where the two side jets enter.
    nx, ny, nz = [(10, 5, 3), (18, 7, 5), (26, 9, 5), (34, 11, 7)][level]
    box = box_mesh(size=(300e-6, 100e-6, 60e-6), shape=(nx + 1, ny, nz))
    points = box.points.copy()
    points[:, 0] = np.interp(points[:, 0], np.array([0, level + 2, 3 * level + 5, nx]) * 300e-6 / nx, [0, 37.5e-6, 112.5e-6, 300e-6])
    mesh = FunctionSpace(points=points, cells=box.cells)
    flow = focused_flow(mesh=mesh, sample_rate=sample_rate, sheath_rates=sheath_rates, relaxation=1.0)
    seeds = np.array([[4, y, z] for z in [20, 30, 40] for y in np.linspace(25, 75, 9)]) * 1e-6
    duration = 1.4 * 300e-6 * 100e-6 * 60e-6 / flow["rates"].sum()
    paths = trace_particles(mesh=mesh, velocity=flow["flow"].velocity, seeds=seeds, duration=duration, steps=steps, diameter=diameter, temperature=temperature, seed=seed)
    events = crossing_events(paths=paths, plane=225e-6)
    signal = beam_signal(paths=paths, center=[225e-6, 50e-6, 30e-6], waist=[12e-6, 20e-6, 25e-6])
    width = np.ptp(events["position"][:, 1]) if len(events["time"]) == len(seeds) else None
    return dict(mesh=mesh, **flow, paths=paths, events=events, signal=signal, width=width)


def design_focus(*, sample_rate, candidates, target, max_drop, offsets=(0.0,), level=0) -> dict[str, object]:
    """Rank paired sheath settings under independent rate uncertainties.

    Parameters
    ----------
    sample_rate : float
        Fixed sample flow in m³/s.
    candidates : array_like
        Nominal rate pairs (N, 2) in m³/s.
    target : float
        Desired lateral stream center in m from the lower wall.
    max_drop : float
        Maximum sample-to-outlet mean pressure difference in Pa.
    offsets : sequence
        Fractional side rate perturbations, applied independently.
        The nominal setting is always tested.
    level : int
        Sheath study mesh level.

    Returns
    -------
    dict
        Worst lateral distance to target, pressure constraint and
        feasibility by design. Best is an index, or None if infeasible.
        Repeat at higher resolution before accepting a design.
    """
    sample_rate = _magnitude(sample_rate, "m**3/s")
    candidates = _magnitude(candidates, "m**3/s")
    target = _magnitude(target, "m")
    max_drop = _magnitude(max_drop, "Pa")
    rates = _real(values=candidates, name="candidates")
    offsets = np.unique(np.r_[0.0, _real(values=offsets, name="offsets")])
    if rates.ndim != 2 or rates.shape[1] != 2 or not len(rates) or np.any(rates < 0) or np.min(offsets) <= -1 or not 0 <= target <= 100e-6 or not 0 < max_drop < np.inf:
        raise ValueError("Check rate pairs, uncertainties, target and pressure limit")
    scores = []
    cache = {}
    for pair in rates:
        worst = 0.0
        drop = 0.0
        complete = True
        for lower in offsets:
            for upper in offsets:
                key = tuple(pair * (1 + np.array([lower, upper])))
                if key not in cache:
                    run = sheath_study(sample_rate=sample_rate, sheath_rates=key, level=level)
                    distance = float(np.max(abs(run["events"]["position"][:, 1] - target))) if run["width"] is not None else None
                    cache[key] = distance, float(run["pressures"][0] - run["pressures"][1])
                radius, pressure = cache[key]
                complete &= radius is not None
                worst = max(worst, radius or 0.0)
                drop = max(drop, pressure)
        scores.append(dict(rates=pair.tolist(), radius=worst if complete else None, drop=drop, feasible=complete and drop <= max_drop))
    best = min((i for i, row in enumerate(scores) if row["feasible"]), key=lambda i: scores[i]["radius"], default=None)
    return dict(scores=scores, best=best, evaluations=len(cache))


def cytometer(*, paths, diameter, wavelength, particle_index, power, medium_index=1.333, angle=(2, 15), center=(225e-6, 50e-6, 30e-6), waist=(12e-6, 25e-6), efficiency=0.7, seed=0) -> dict[str, object]:
    """Sample incoherent scattering by homogeneous lossless spheres.

    Parameters
    ----------
    paths : dict
        Three-dimensional trace_particles output with times in seconds.
    diameter, wavelength : float
        Sphere diameter and vacuum wavelength in m. Size parameter 0.01 to 100.
    particle_index, medium_index : float
        Positive real indices with relative index between 0.5 and 2.
    power : float
        Unpolarized laser power in W, propagating along Y.
    angle : pair
        Inner and outer polar angles in degrees for full azimuth collection.
    center, waist : array_like
        Beam center (XYZ) and transverse 1/e² radii (XZ) in m.
    efficiency : float
        Quantum efficiency, between zero and one.
    seed : int
        Poisson counting seed.

    Returns
    -------
    dict
        Collection and total scattering cross sections in m², sampled power
        in W, expected photoelectrons and Poisson counts per time interval.
        Assumes negligible divergence, uniform spheres and no multiple scattering.
    """
    diameter = _magnitude(diameter, "m")
    wavelength = _magnitude(wavelength, "m")
    particle_index = _magnitude(particle_index, "dimensionless")
    power = _magnitude(power, "W")
    medium_index = _magnitude(medium_index, "dimensionless")
    center = _magnitude(center, "m")
    waist = _magnitude(waist, "m")
    if (
        not np.all(np.isfinite([diameter, wavelength, particle_index, power, medium_index, efficiency, *angle, *waist]))
        or min(diameter, wavelength, particle_index, medium_index, *waist) <= 0
        or power < 0
        or not 0 <= efficiency <= 1
        or len(waist) != 2
        or len(angle) != 2
        or not 0 <= angle[0] < angle[1] <= 180
    ):
        raise ValueError("Check optical inputs and collection angles.")
    k = 2 * np.pi * medium_index / wavelength
    x = k * diameter / 2
    m = particle_index / medium_index
    if not 0.01 <= x <= 100 or not 0.5 <= m <= 2:
        raise ValueError("Unsupported size parameter or index ratio.")
    order = int(np.ceil(x + 4.1 * x ** (1 / 3) + 3))
    # Downward logarithmic derivative, upward Riccati-Bessel recurrence.
    d = np.zeros(max(order, int(m * x)) + 51)
    for n in range(len(d) - 1, 0, -1):
        t = n / (m * x)
        d[n - 1] = t - 1 / (t + d[n])
    lo, hi = np.cos(np.deg2rad(angle[::-1]))
    nodes, weights = np.polynomial.legendre.leggauss(order + 1)
    mu = (hi + lo + (hi - lo) * nodes) / 2
    prev = np.sin(x) + 1j * np.cos(x)
    current = prev / x - np.cos(x) + 1j * np.sin(x)
    first, second = 0j, 0j
    total = 0.0
    old, angular = 0.0, 1.0
    for n in range(1, order + 1):
        u, v = d[n] / m + n / x, m * d[n] + n / x
        a = (u * current.real - prev.real) / (u * current - prev)
        b = (v * current.real - prev.real) / (v * current - prev)
        total += (2 * n + 1) * (abs(a) ** 2 + abs(b) ** 2)
        tau = n * mu * angular - (n + 1) * old
        factor = (2 * n + 1) / (n * (n + 1))
        first += factor * (a * angular + b * tau)
        second += factor * (b * angular + a * tau)
        old, angular = angular, ((2 * n + 1) * mu * angular - (n + 1) * old) / n
        prev, current = current, (2 * n + 1) * current / x - prev
    section = np.pi * (hi - lo) / (2 * k * k) * (weights @ (abs(first) ** 2 + abs(second) ** 2))
    peak = 2 * power * section / (np.pi * waist[0] * waist[1])
    signal = beam_signal(paths=paths, center=center, waist=[waist[0], 1e30, waist[1]], weights=peak)
    expected = (signal[:-1] + signal[1:]) * 0.5 * np.diff(paths["time"]) * efficiency * wavelength / (6.62607015e-34 * 299792458)
    return dict(collected=section, total=2 * np.pi * total / (k * k), power=signal, expected=expected, counts=np.random.default_rng(seed).poisson(expected))
