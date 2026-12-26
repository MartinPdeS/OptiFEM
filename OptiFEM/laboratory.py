"""Bounded engineering experiments for the Studio digital laboratory."""

from functools import lru_cache
from math import erf
import numpy as np
from .equations import reaction_diffusion
from .wake import cylinder_wake
from .focusing import sheath_study, cytometer
from .time_domain import yee_pulse
from .continuum import laminar_flow
from .potential import acoustic_pressure, acoustic_resonance, magnetostatic_2d
from .coupling import CoupledSystem
from .ring import Microring
from .polarimetry import retarder, mueller_matrix
from .box_solver import BoxPoisson
from .inverse_design import PortOptimizer
from .meshes import rectangle_mesh, box_mesh
from .fluidics import suspension_step
from .photonics import PlanarMaxwell, connect_ports
from .optimization import robust_front
from ._native import ConvergenceError


def _report(*, axes, maps, metrics, refinement, levels, values, reference, interpretation):
    """Package ascending uniform sample axes and row-major fields for export."""
    return dict(axes=axes, maps={name: np.asarray(field).tolist() for name, field in maps.items()}, metrics={name: float(value) for name, value in metrics.items()}, refinement=refinement, levels=list(levels), values=list(map(float, values)), reference=reference, interpretation=interpretation)


@lru_cache(maxsize=3)
def _focused_paths(*, sample, lower, upper):
    """Reuse the velocity and particle paths across optical parameter changes."""
    levels = []
    drops = []
    widths = []
    for level in range(3):
        run = sheath_study(sample_rate=sample * 1e-12, sheath_rates=np.array([lower, upper]) * 1e-12, level=level)
        mesh = run["mesh"]
        levels.append(len(mesh.cells))
        drops.append(float(run["pressures"][0] - run["pressures"][1]))
        widths.append(None if run["width"] is None else float(run["width"] * 1e6))
    # Resample the graded midplane onto the uniform plot grid.
    x, y, z = mesh.points.T
    mid = np.isclose(z, 30e-6, rtol=0, atol=1e-12)
    speed = np.linalg.norm(run["flow"].velocity, axis=1) * 1e3
    maps = {}
    for title, values in (("Speed (mm/s)", speed), ("Pressure (Pa)", run["flow"].pressure)):
        rows = []
        for row in np.unique(y):
            ids = np.flatnonzero(mid & (y == row))
            ids = ids[np.argsort(x[ids])]
            rows.append(np.interp(np.linspace(0, 300e-6, 201), x[ids], values[ids]))
        maps[title] = rows
    return run, maps, levels, tuple(drops), tuple(widths)


def _sheath(*, sample, lower, upper, diameter, wavelength, index, power, aperture):
    """Measure passage through a virtual detector downstream of two side ports."""
    run, maps, levels, drops, widths = _focused_paths(sample=sample, lower=lower, upper=upper)
    events = run["events"]
    detector = cytometer(paths=run["paths"], diameter=diameter * 1e-6, wavelength=wavelength * 1e-9, particle_index=index, power=power * 0.001, angle=(2, aperture))
    count = len(events["time"])
    metrics = {"Peak optical power (nW)": max(detector["power"]) * 1e9, "Photoelectrons": sum(detector["counts"]), "Collected area (µm²)": detector["collected"] * 1e12, "Final count / 27": count, "Pressure drop (Pa)": drops[-1], "Outlet (nL/s)": run["outlet"] * 1e12}
    if run["width"] is not None:
        metrics["Core span (µm)"] = widths[-1]
    report = _report(
        axes=[["Length (µm)", 0, 300], ["Width (µm)", 0, 100]],
        maps=maps,
        metrics=metrics,
        refinement="Tetrahedra · pressure drop (Pa)",
        levels=levels,
        values=drops,
        reference=f"Sample and sheath flows sum to {sample + lower + upper:g} nL/s. The outlet should carry this total. Relative flux defect {run['imbalance']:.2g}.",
        interpretation="Opposed jets squeeze the central sample. The detector at 225 µm measures first crossings. Span covers the 27 seeded trajectories. The laser illuminates independent tracer spheres in water. Diameter affects scattering only. A 2° central stop excludes the direct beam. Counts include shot noise at 70% quantum efficiency.",
    )
    if count < 27:
        report["warning"] = "Incomplete detection. A width requires all 27 particles."
    paths = run["paths"]
    report["channel"] = dict(
        points=(paths["positions"] * 1e6).round(5).tolist(),
        time=(paths["time"] * 1000).tolist(),
        stops=[float(t * 1000) if np.isfinite(t) else None for t in paths["stop"]],
        signal=(detector["power"] * 1e9).tolist(),
        electrons=detector["counts"].tolist(),
        expected=detector["expected"].tolist(),
        crossings=(events["time"] * 1000).tolist(),
        ids=events["particle"].tolist(),
        positions=(events["position"] * 1e6).tolist(),
        widths=list(widths),
    )
    return report


def _suspension(*, diameter, drive, viscosity):
    """Apply a constant lateral force to three spheres and resolve fluid feedback."""
    peaks = []
    for n in (5, 7, 9):
        mesh = box_mesh(size=(100e-6,) * 3, shape=(n,) * 3)
        fluid = np.zeros_like(mesh.points)
        centers = np.array([[30, 40, 50], [50, 50, 50], [70, 55, 50]]) * 1e-6
        velocity = np.zeros_like(centers)
        for _ in range(4):
            step = suspension_step(mesh=mesh, previous=fluid, positions=centers, velocities=velocity, diameter=diameter * 1e-6, particle_density=1050, stiffness=0.00001, dt=2e-7, viscosity=viscosity * 0.001, density=1000, boundary_velocity=0, external_force=[drive * 1e-12, 0, 0])
            fluid = step["flow"].velocity
            centers, velocity = step["positions"], step["velocities"]
        peaks.append(np.linalg.norm(fluid, axis=1).max() * 1e6)
    x, y, z = mesh.points.T
    mid = np.where(np.isclose(z, 50e-6))[0]
    ids = mid[np.lexsort((x[mid], y[mid]))]
    return _report(
        axes=[["X (µm)", 0, 100], ["Y (µm)", 0, 100]],
        maps={"Fluid speed (µm/s)": np.linalg.norm(fluid[ids], axis=1).reshape(n, n) * 1e6, "Pressure (Pa)": step["flow"].pressure[ids].reshape(n, n)},
        metrics={"Peak fluid speed (µm/s)": peaks[-1], "Mean particle speed (µm/s)": np.mean(velocity[:, 0]) * 1e6, "Fluid reaction (pN)": step["reaction"][:, 0].sum() * 1e12},
        refinement="Nodes per side · peak fluid speed (µm/s)",
        levels=[5, 7, 9],
        values=peaks,
        reference="At zero drive both phases remain stationary.",
        interpretation="Three particles in a closed cube transfer drag to the fluid over 0.8 µs. Point forces give mesh-sensitive local peaks. Compare integrated reaction for quantitative work.",
    )


def _reaction(*, rate, diffusion, duration, expression="k*u*(1-u)"):
    """Evolve a Gaussian concentration on an insulated unit square."""
    levels = [9, 17, 33]
    means = []
    for n in levels:
        mesh = rectangle_mesh(size=(1, 1), shape=(n - 1, n - 1))
        x, y = mesh.points.T
        initial = 0.7 * np.exp(-30 * ((x - 0.35) ** 2 + (y - 0.5) ** 2))
        problem = reaction_diffusion(mesh=mesh, diffusivity=diffusion, reaction=expression, rates={"k": rate}, max_iterations=12)
        for state in problem.integrate(initial=initial, times=np.linspace(0, duration, 33), theta=0.5):
            final = state.values
        means.append(np.sum(mesh.mass() @ final))
    order = np.lexsort((x, y))
    return _report(
        axes=[["X (m)", 0, 1], ["Y (m)", 0, 1]],
        maps={"Final concentration": final[order].reshape(n, n), "Initial concentration": initial[order].reshape(n, n)},
        metrics={"Mean": means[-1], "Peak": max(final)},
        refinement="Nodes per side · mean",
        levels=levels,
        values=means,
        reference="Set k to zero with the default law to conserve total concentration.",
        interpretation="Insulated square with dimensionless concentration u. Reaction (1/s): " + expression + ". Compare spatial resolution at 32 fixed time steps.",
    )


def _waveplate(*, angle, thickness, tolerance, bandwidth):
    """Minimize the worst residual copolarized power for a lossless retarder."""
    waves = np.linspace(1550 - bandwidth / 2, 1550 + bandwidth / 2, 151)
    angles = np.linspace(0, 90, 91)
    phase = 2 * np.pi * 90 * thickness / waves
    matrices = retarder(retardance=phase, angle=np.deg2rad(angles[:, None]))
    output = matrices[..., :, 0]
    circular = 2 * (output[..., 0].conj() * output[..., 1]).imag
    counts = [21, 81, 321]
    losses = []
    for count in counts:
        designs = np.linspace(6, 11, count)
        fabricated = designs[:, None, None] + np.array([-tolerance, 0, tolerance])[None, :, None] * 1e-3
        responses = retarder(retardance=2 * np.pi * 90 * fabricated / waves, angle=np.deg2rad(angle))
        failure = abs(responses[..., 0, 0]) ** 2
        score = failure.max(axis=(1, 2))
        best = score.argmin()
        losses.append(100 * score[best])
    selected = retarder(retardance=phase, angle=np.deg2rad(angle))
    report = _report(
        axes=[["Wavelength (nm)", waves[0], waves[-1]], ["Fast axis (°)", 0, 90]],
        maps={"Cross polarization (%)": 100 * abs(output[..., 1]) ** 2, "Circular Stokes V": circular},
        metrics={"Center conversion (%)": 100 * abs(selected[75, 1, 0]) ** 2, "Worst conversion (%)": 100 * min(abs(selected[:, 1, 0]) ** 2), "Recommended (µm)": designs[best], "Optimized worst loss (%)": losses[-1]},
        refinement="Thickness candidates · worst leakage (%)",
        levels=counts,
        values=losses,
        reference="At 1550 nm the exact half-wave thickness is 8.6111 µm for Δn = 0.09. A 45° fast axis converts all x power to y.",
        interpretation="The map uses the selected thickness. The search holds angle fixed and samples nominal and both thickness limits across the band. Ideal normal incidence with constant birefringence, without reflections or absorption.",
    )
    report["polarization"] = dict(wavelengths=waves.tolist(), mueller=mueller_matrix(jones=selected).tolist(), optimum=float(designs[best]))
    return report


def _acoustic_cavity(*, length, speed):
    """Measure the sixth longitudinal mode below transverse cutoff."""
    counts = [48, 96, 192]
    errors = []
    target = 3 * speed / (length * 1e-3)
    for count in counts:
        mesh = rectangle_mesh(size=(length * 1e-3, 0.064), shape=(count, 8))
        frequency, mode, residual = acoustic_resonance(space=mesh, speed=speed, target=target)
        errors.append(abs(frequency - target))
    x, y = mesh.points.T
    exact = np.cos(6 * np.pi * x / (length * 1e-3))
    if mode @ exact < 0:
        mode = -mode
    order = np.lexsort((x, y))
    return _report(
        axes=[["Length (mm)", 0, length], ["Height (mm)", 0, 64]],
        maps={"Pressure mode": mode[order].reshape(9, -1), "Signed error": (mode - exact)[order].reshape(9, -1)},
        metrics={"Resonance (Hz)": frequency, "Rigid reference (Hz)": target, "Relative residual": residual},
        refinement="Axial intervals · frequency error (Hz)",
        levels=counts,
        values=errors,
        reference="Sixth longitudinal resonance at 3c/L. Russell, Parker and Hughes measured 1698 Hz at 610 mm. Compare only at the reference geometry.",
        interpretation="Rigid walls and a uniform cross section make this mode independent of depth. Shortening the tube raises its resonance. The ideal-wall model omits the microphone and speaker.",
    )


def _magnet(*, current, permeability):
    """Resolve the magnetic potential of a sinusoidal axial winding density."""
    counts = [8, 16, 32]
    errors = []
    mu = 4e-7 * np.pi * permeability
    for count in counts:
        mesh = rectangle_mesh(size=(0.002, 0.002), shape=(count, count))
        u, v = mesh.points[mesh.cells].mean(axis=1).T
        density = current * 1e6 * np.sin(1000 * np.pi * u) * np.sin(500 * np.pi * v)
        potential, flux = magnetostatic_2d(space=mesh, permeability=mu, current_density=density)
        x, y = mesh.points.T
        exact = mu * current * 1e6 * np.sin(1000 * np.pi * x) * np.sin(500 * np.pi * y) / (1.25e6 * np.pi**2)
        errors.append(np.linalg.norm(potential - exact) / np.linalg.norm(exact))
    order = np.lexsort((x, y))
    return _report(
        axes=[["Width (mm)", 0, 2], ["Height (mm)", 0, 2]],
        maps={"Axial potential (nT m)": 1e9 * potential[order].reshape(count + 1, -1), "Signed error (nT m)": 1e9 * (potential - exact)[order].reshape(count + 1, -1)},
        metrics={"Peak flux density (mT)": 1e3 * max(np.linalg.norm(flux, axis=1)), "Relative error (%)": 100 * errors[-1]},
        refinement="Intervals · relative potential error",
        levels=counts,
        values=errors,
        reference="Two opposite current lobes have zero net current. For this sinusoidal source the exact potential is μJ divided by the squared spatial wavenumber.",
        interpretation="The outer wall fixes the axial potential to zero. A uniform linear permeability scales the field. This model excludes saturation.",
    )


def _pulse(*, index, width):
    """Split a periodic Gaussian sheet into left and right traveling waves."""
    counts = [48, 96, 192]
    errors = []
    for count in counts:
        length = 12e-6
        step = length / count
        x = np.arange(count) * step
        sheet = np.zeros((count, 2, 2, 3))
        sheet[..., 1] = np.exp(-(((x[:, None, None] - length / 2) / (width * 1e-6)) ** 2))
        run = yee_pulse(spacing=step, permittivity=np.full((count, 2, 2), index**2), electric=sheet, steps=count, probes=[(i, 0, 0, 1) for i in range(count)])
        # H(-dt/2)=0 centers the free solution at -dt/2.
        distance = (run["time"][:, None] + run["dt"] / 2) * 299792458 / index
        exact = sum(np.exp(-((((x + sign * distance) % length - length / 2) / (width * 1e-6)) ** 2)) for sign in (-1, 1)) / 2
        errors.append(np.sqrt(np.mean((run["traces"] - exact) ** 2)))
    return _report(
        axes=[["Position (µm)", 0, x[-1] * 1e6], ["Time (fs)", 0, run["time"][-1] * 1e15]],
        maps={"Electric field (V/m)": run["traces"], "Signed error (V/m)": run["traces"] - exact},
        metrics={"Transit time (fs)": length * index / 299792458 * 1e15, "Time step (fs)": run["dt"] * 1e15, "RMS error (V/m)": errors[-1]},
        refinement="Axial cells · RMS error (V/m)",
        levels=counts,
        values=errors,
        reference="Two half-amplitude Gaussian profiles propagate at c/n. The initial magnetic field vanishes one half step before the first sample.",
        interpretation="The pulse wraps at the periodic ends. Narrow pulses populate more high frequencies and need smaller cells. The 3D grid is uniform across the sheet.",
    )


def _duct(*, frequency, speed):
    """Compare the driven pressure field to a rigidly terminated tube."""
    counts = [12, 24, 48]
    errors = []
    for count in counts:
        mesh = rectangle_mesh(size=(1, 0.2), shape=(count, 8))
        pressure = acoustic_pressure(space=mesh, speed=speed, frequency=frequency, drive="x_min")
        x, y = mesh.points.T
        k = 2 * np.pi * frequency / speed
        exact = np.cos(k * (1 - x)) / np.cos(k)
        errors.append(np.sqrt(np.mean(abs(pressure - exact) ** 2)))
    order = np.lexsort((x, y))
    return _report(
        axes=[["Length (m)", 0, 1], ["Height (m)", 0, 0.2]],
        maps={"Pressure (Pa)": pressure.real[order].reshape(9, -1), "Error (Pa)": abs(pressure - exact)[order].reshape(9, -1)},
        metrics={"Peak (Pa)": max(abs(pressure)), "First resonance (Hz)": speed / 4, "RMS error (Pa)": errors[-1]},
        refinement="Axial intervals · RMS error (Pa)",
        levels=counts,
        values=errors,
        reference="The rigid end has zero normal pressure gradient. The inlet imposes 1 Pa. The first quarter-wave resonance is c/(4 L).",
        interpretation="Approaching the resonance amplifies the standing wave. This homogeneous lossless tube omits viscous wall losses.",
    )


def _channel(*, velocity, viscosity):
    """Pressure-driven planar flow with prescribed parabolic inlet and outlet."""
    counts = [5, 9, 17]
    errors = []
    for count in counts:
        mesh = rectangle_mesh(size=(4e-3, 1e-3), shape=(2 * count - 2, count - 1))
        x, y = mesh.points.T
        profile = 4 * (velocity * 1e-3) * (y / 1e-3) * (1 - y / 1e-3)
        boundary = np.unique(mesh.boundary_facets)
        flow = laminar_flow(mesh=mesh, viscosity=viscosity * 1e-3, density=1000, boundary_velocity=np.column_stack((profile[boundary], np.zeros(len(boundary)))))
        errors.append(np.sqrt(np.mean((flow.velocity[:, 0] - profile) ** 2)) * 1e3)
    order = np.lexsort((x, y))
    return _report(
        axes=[["Length (mm)", 0, 4], ["Height (mm)", 0, 1]],
        maps={"Axial speed (mm/s)": 1e3 * flow.velocity[order, 0].reshape(count, -1), "Transverse speed (mm/s)": 1e3 * flow.velocity[order, 1].reshape(count, -1)},
        metrics={"Peak (mm/s)": 1e3 * max(flow.velocity[:, 0]), "Reynolds number": velocity / viscosity, "RMS error (mm/s)": errors[-1]},
        refinement="Transverse nodes · RMS velocity error",
        levels=counts,
        values=errors,
        reference="Fully developed flow has u = 4 U y/H (1 − y/H). Reynolds number uses peak speed, gap and a density of 1000 kg/m³.",
        interpretation="The inlet and outlet impose the analytical profile. Inspect the transverse component to see numerical departures from parallel flow.",
    )


def _trap(*, power, radius, waist):
    """Evaluate the lateral Gaussian potential and finite-difference curvature."""
    width = waist * 1e-6
    contrast = (1.59 / 1.33) ** 2
    depth = 4 * 1.33 * (radius * 1e-9) ** 3 * (contrast - 1) / (contrast + 2) * power * 1e-3 / (299792458 * width**2)
    levels = [4, 8, 16, 32]
    stiffness = [-2 * depth * np.expm1(-2 / n**2) / (width / n) ** 2 * 1e6 for n in levels]
    # Integrate Stokes drag in units of the small-displacement relaxation time.
    relaxation = 6 * np.pi * 0.00089 * radius * 1e-9 * width**2 / (4 * depth)
    positions = [0.6 * waist]
    for _ in range(120):
        start = positions[-1]
        middle = start - start * np.exp(-2 * (start / waist) ** 2) / 40
        positions.append(start - middle * np.exp(-2 * (middle / waist) ** 2) / 20)
    axis = np.linspace(-1.5, 1.5, 181)
    x, y = np.meshgrid(axis, axis)
    thermal = depth / (1.380649e-23 * 298)
    profile = np.exp(-2 * (x * x + y * y) / waist**2)
    report = _report(
        axes=[["x (µm)", -1.5, 1.5], ["y (µm)", -1.5, 1.5]],
        maps={"Binding depth (kBT)": thermal * profile, "Lateral force Fx (pN)": -4 * depth * 1e18 * x * profile / waist**2},
        metrics={"Depth (kBT)": thermal, "Stiffness (pN/µm)": stiffness[-1], "Exact (pN/µm)": 4e6 * depth / width**2},
        refinement="Samples per waist · stiffness (pN/µm)",
        levels=levels,
        values=stiffness,
        reference="Differentiating the Gaussian gives 4U₀/w² at the focus.",
        interpretation="Tightening the focus steepens the restoring force. Compare binding energy with thermal energy at 298 K. This transverse Rayleigh model uses a polystyrene bead in water and omits axial radiation pressure and Brownian motion.",
    )

    report["trajectory"] = {"x": positions, "time_ms": (np.arange(121) * relaxation * 50).tolist()}
    return report


def _mirror(*, voltage, gap, thickness):
    """Project parallel-plate pressure onto a clamped circular plate mode."""
    rigidity = 160e9 * (thickness * 1e-6) ** 3 / (12 * (1 - 0.22**2))
    clearance = gap * 1e-6
    linear = 8.8541878128e-12 * voltage**2 / (2 * clearance**2) * (100e-6) ** 4 / (64 * rigidity)
    levels = [8, 16, 32, 64]
    values = []
    for n in levels:
        # Equal-area annuli, with modal area integral equal to one third.
        shape = (1 - (np.arange(n) + 0.5) / n) ** 2
        sag = linear
        for _ in range(60):
            updated = 3 * linear * np.mean(shape / (1 - sag * shape / clearance) ** 2)
            if updated >= clearance or not np.isfinite(updated):
                raise ValueError("Reduce drive or increase clearance to avoid pull-in.")
            if abs(updated - sag) < 1e-15:
                break
            sag = updated
        else:
            raise ConvergenceError("Plate equilibrium did not converge.")
        values.append(updated * 1e9)
    x, y = np.meshgrid(*[np.linspace(-100, 100, 161)] * 2)
    surface = values[-1] * np.maximum(0, 1 - (x * x + y * y) / 10000) ** 2
    return _report(
        axes=[["x (µm)", -100, 100], ["y (µm)", -100, 100]],
        maps={"Deflection (nm)": surface, "Reflected phase at 633 nm (rad)": 4 * np.pi * surface / 633},
        metrics={"Sag (nm)": values[-1], "Linear (nm)": linear * 1e9, "Clearance left (%)": 100 * (1 - updated / clearance)},
        refinement="Radial zones · central sag (nm)",
        levels=levels,
        values=values,
        reference="Uniform initial pressure p gives pR⁴/(64D) for an ideal clamped plate.",
        interpretation="As the gap closes, electrostatic attraction increases. A single bending mode approximates a 100 µm radius plate. The model omits residual stress, fringing and dynamic pull-in.",
    )


def _separator(*, speed, energy, radius):
    """Integrate plug-flow acoustic migration using explicit midpoint steps."""
    k = np.pi / 100
    # y in micrometres, x in millimetres. Acoustic contrast 0.15, viscosity 1 mPa s.
    rate = 2 * np.array([1.0, radius]) ** 2 * k * energy * 0.15 / (3 * 1e-3 * speed)
    exact = np.arctan(np.tan(k * 10) * np.exp(2 * k * rate * 10)) / k
    levels = [80, 160, 320, 640]
    values = []
    for n in levels:
        paths = np.zeros((n + 1, 2))
        paths[0] = 10
        step = 10 / n * rate
        for i in range(n):
            middle = paths[i] + 0.5 * step * np.sin(2 * k * paths[i])
            paths[i + 1] = paths[i] + step * np.sin(2 * k * middle)
        values.append(paths[-1, 1] - paths[-1, 0])
    y = np.linspace(0, 100, 141)[:, None, None]
    tracks = np.exp(-0.5 * ((y - paths) / [1, radius]) ** 2)
    return _report(
        axes=[["Downstream (mm)", 0, 10], ["Channel (µm)", 0, 100]],
        maps={"Tracks · small (−) / large (+)": tracks[:, :, 1] - tracks[:, :, 0]},
        metrics={"Separation (µm)": values[-1], "Exact (µm)": exact[1] - exact[0], "Large outlet (µm)": paths[-1, 1]},
        refinement="Axial steps · separation (µm)",
        levels=levels,
        values=values,
        reference="The exact trajectory has tan(πy/W) growing exponentially with distance. Both particles enter at 10 µm.",
        interpretation="The larger bead moves faster toward the central pressure node. Excess residence time brings both sizes together again. Bands show bead radii around deterministic paths for a 1 µm reference and your bead. Plug flow excludes diffusion and wall effects.",
    )


def _grating(*, period, angle, offset):
    """Integrate normalized overlap of a leaky aperture and tilted Gaussian."""
    wavelength = 1.55
    matched = np.degrees(np.arcsin(2.6 - wavelength / (period * 1e-3)))
    angles = np.linspace(-5, 30, 141)
    offsets = np.linspace(-10, 10, 101)
    levels = [16, 32, 64, 128]
    values = []
    for n in levels:
        x = (np.arange(n) + 0.5) * 24 / n
        mismatch = 2 * np.pi * ((2.6 - np.sin(np.radians(np.r_[angles, angle]))) / wavelength - 1000 / period)
        aperture = np.sqrt(0.16) * np.exp(-0.08 * x + 1j * mismatch[:, None] * x)
        fiber = (2 / np.pi) ** 0.25 / np.sqrt(5.2) * np.exp(-(((x - 10 - np.r_[offsets, offset][:, None]) / 5.2) ** 2))
        overlap = 100 * abs(fiber @ aperture.T * 24 / n) ** 2
        values.append(overlap[-1, -1])
    return _report(
        axes=[["Tilt (°)", -5, 30], ["Offset (µm)", -10, 10]],
        maps={"Mode overlap (%)": overlap[:-1, :-1]},
        metrics={"Coupled (%)": values[-1], "Phase match (°)": matched, "Best sampled (%)": overlap[:-1, :-1].max()},
        refinement="Aperture strips · coupled power (%)",
        levels=levels,
        values=values,
        reference="At 1550 nm the constructive angle satisfies sin θ = 2.6 − λ/Λ in air.",
        interpretation="Align tilt for phase matching, then shift the fiber toward the stronger end of the grating. This 1D overlap assumes all leakage radiates upward. It omits back reflection and transverse mismatch.",
    )


def _ensemble(*, count, spacing, radius):
    """Solve retarded vector dipoles with lossless radiation reaction in nm."""
    k = 2 * np.pi / 532
    count = int(count)
    centers = np.column_stack((np.arange(count) % 3, np.arange(count) // 3, np.zeros(count))) * spacing
    displacement = centers[:, None] - centers
    distance = np.linalg.norm(displacement, axis=2) + np.eye(count)
    direction = displacement / distance[:, :, None]
    radial = direction[:, :, :, None] * direction[:, :, None, :]
    r = distance[:, :, None, None]
    green = np.exp(1j * k * r) / (4 * np.pi * r) * (k * k * (np.eye(3) - radial) + (1 / r**2 - 1j * k / r) * (3 * radial - np.eye(3)))
    inverse = (2.25 + 2) / (4 * np.pi * radius**3 * (2.25 - 1)) - 1j * k**3 / (6 * np.pi)
    green[np.arange(count), np.arange(count)] = -inverse * np.eye(3)
    illumination = np.tile([1.0, 0.0, 0.0], count)
    moments = np.linalg.solve(-green.transpose(0, 2, 1, 3).reshape(3 * count, -1), illumination).reshape(count, 3)
    levels = [8, 16, 32, 64]
    values = []
    for n in levels:
        phi, theta = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * n + 1), np.linspace(0, np.pi, n + 1))
        ray = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=-1)
        far = np.exp(-1j * k * (ray @ centers.T)) @ moments
        pattern = (k * k / (4 * np.pi)) ** 2 * np.sum(abs(np.cross(ray, far)) ** 2, axis=-1)
        values.append(np.sum(pattern[:, :-1] * np.sin(theta[:, :-1])) * (np.pi / n) ** 2)
    extinction = k * moments[:, 0].imag.sum()
    return _report(
        axes=[["Azimuth (°)", 0, 360], ["Polar angle (°)", 0, 180]],
        maps={"Scattering (nm²/sr)": pattern},
        metrics={"Scattered (nm²)": values[-1], "Extinction (nm²)": extinction, "Per bead (nm²)": values[-1] / count},
        refinement="Polar intervals · cross section (nm²)",
        levels=levels,
        values=values,
        reference="For lossless particles the optical theorem predicts total scattering from the forward field alone.",
        interpretation="Increasing the pitch redistributes power between interference lobes. A 532 nm x-polarized wave illuminates a three-column array in air along z. Each glass sphere is one interacting electric dipole. Angular refinement cannot recover higher multipoles.",
    )


def _cavity(*, pairs, index, wavelength):
    """Propagate E and normalized H backward through a symmetric Bragg defect."""
    mirror = [index, 1.45] * int(pairs)
    layers = mirror + [index] + mirror[::-1]
    levels = [32, 64, 128, 256]
    values = []
    for n in levels:
        waves = np.r_[np.linspace(1450, 1650, n + 1), wavelength]
        electric = np.ones(len(waves), complex)
        magnetic = electric.copy()
        fields = [electric]
        for j, material in enumerate(layers):
            phase = np.pi / 2 * 1550 / waves * (2 if j == len(mirror) else 1)
            cosine = np.cos(phase)
            sine = -1j * np.sin(phase)
            electric, magnetic = cosine * electric + sine * magnetic / material, cosine * magnetic + sine * material * electric
            fields.append(electric)
        transmission = abs(2 / (electric + magnetic)) ** 2
        intensity = abs(np.array(fields).T[:, ::-1]) ** 2 * transmission[:, None]
        values.append((transmission[1:n].sum() + 0.5 * (transmission[0] + transmission[n])) * 200 / n)
    return _report(
        axes=[["Interface", 0, len(layers)], ["Wavelength (nm)", 1450, 1650]],
        maps={"Field enhancement |E/Eᵢ|²": intensity[:-1]},
        metrics={"Transmission (%)": 100 * transmission[-1], "Peak |E/Eᵢ|²": intensity[-1].max(), "At 1550 nm (%)": 100 * transmission[n // 2]},
        refinement="Spectral intervals · integrated transmission (nm)",
        levels=levels,
        values=values,
        reference="At the half-wave defect resonance (1550 nm), the symmetric lossless stack transmits 100%.",
        interpretation="Extra mirror pairs confine light more strongly and narrow the transmission peak. Check the integral before trusting spectral resolution. This 1D photonic crystal uses normal incidence, air leads and quarter-wave layers with low index 1.45.",
    )


def _splitter(*, target, smoothing, steps, tolerance=0, fill=100):
    """Optimize mode powers on a planar FEM mesh and inspect the resulting field."""
    mesh = rectangle_mesh(size=(2e-6, 1.2e-6), shape=(24, 16))
    x, y = mesh.points[mesh.cells].mean(1).T
    design = (abs(x - 1e-6) < 0.45e-6) & (y > 0.45e-6)
    optimizer = PortOptimizer(mesh=mesh, design=design, background=1, material=2, wavelengths=[1e-6], targets={2: target / 100, 3: 1 - target / 100}, radius=smoothing * 1e-9, variations=[0, -tolerance, tolerance] if tolerance else [0], aggregation="worst")
    state = optimizer.optimize(initial=np.full(design.sum(), 0.37), iterations=int(steps), max_fill=fill / 100)
    eps = np.ones(len(x))
    eps[design] += state.density
    ports = PlanarMaxwell(mesh=mesh, permittivity=eps).ports(wavelength=1e-6)
    grid = dict(x=np.linspace(0, 2e-6, 161), y=np.linspace(0, 1.2e-6, 97))
    amplitude = abs(ports.fields[:, 0])
    fill = mesh.integral_weights(coefficient=eps - 1) / mesh.integral_weights()
    return _report(
        axes=[["x (µm)", 0, 2], ["y (µm)", 0, 1.2]],
        maps={"Normalized |E|": mesh.sample_grid(values=amplitude / amplitude.max(), **grid), "Fill fraction · nodal average": mesh.sample_grid(values=fill, **grid)},
        metrics={"Worst RMS error (%)": 100 * np.sqrt(state.history[-1]), "Mean fill (%)": 100 * np.average(state.density, weights=mesh.measures[design]), "Mode 1 (%)": 100 * state.powers[0, 0], "Mode 2 (%)": 100 * state.powers[0, 1], "All ports (%)": 100 * np.sum(abs(ports.scattering[:, 0]) ** 2)},
        refinement="Accepted steps · mean squared power error",
        levels=range(len(state.history)),
        values=state.history,
        reference="Lossless power across reflected and transmitted channels should total 100%. Step zero is the uniform 37% fill seed.",
        interpretation="The adjoint minimizes worst RMS error over nominal and ±ε offsets, with an area-weighted fill cap. The asymmetric dielectric converts one incident mode into two transmitted modes at 1 µm. A wider filter smooths the insert. This is optimization convergence on a fixed 24 × 16 grid, with continuous fill and conducting sidewalls.",
    )


def _ring(*, heater, wavelength, drive):
    """Iterate scalar Maxwell and substrate-cooled heat FEM on the same triangles."""
    levels = [40, 60, 80]
    values = []
    wave = 2 * np.pi * 1000 / wavelength
    for n in levels:
        # Coordinates in micrometres. Thermal loads are integrated per metre of depth.
        mesh = rectangle_mesh(size=(4.0, 4.0), shape=(n, n))
        nodes = mesh.points
        cells = mesh.cells
        x, y = nodes[cells].mean(1).T
        annulus = abs(np.hypot(x - 2, y - 2.25) - 0.94) < 0.18
        core = annulus | (abs(y - 0.77) < 0.18)
        stiffness = mesh.stiffness()
        sink = mesh.mass(coefficient=0.5)
        heat = (1.4 * stiffness + sink).factorize()
        edge = mesh.boundary_mass()
        outgoing = stiffness - 1j * wave * 1.44 * edge
        incident = (nodes[:, 0] == 0) * np.exp(-(((nodes[:, 1] - 0.77) / 0.25) ** 2))
        source = -2j * wave * 1.44 * (edge @ incident)
        temperature = np.zeros(len(nodes))
        power = heater * annulus / mesh.measures[annulus].sum()
        for iteration in range(1, 21):
            index = np.where(core, 2.1 + 1.86e-4 * temperature[cells].mean(1) + 0.002j, 1.44)
            field = (outgoing - wave**2 * mesh.mass(coefficient=index**2)).solve(rhs=source)
            local = field[cells]
            intensity = (np.sum(abs(local) ** 2, axis=1) + abs(local.sum(1)) ** 2) / 12
            # 0.5 omega epsilon_0 Im(epsilon_r) |E|² integrated over µm², drive in MV/m.
            absorption = 0.5 * wave * 1e6 / 376.730313668 * (index**2).imag * drive**2 * intensity
            updated = heat.solve(rhs=mesh.integral_weights(coefficient=power + absorption))
            residual = np.max(abs(updated - temperature))
            temperature = updated
            if residual < 1e-5:
                break
        else:
            raise ValueError("Thermo-optic feedback did not settle. Reduce input power.")
        values.append(temperature.max())
    grid = dict(x=np.linspace(0, 4, 161), y=np.linspace(0, 4, 161))
    absorbed = absorption @ mesh.measures
    return _report(
        axes=[["x (µm)", 0, 4], ["y (µm)", 0, 4]],
        maps={"Electric field |Ez| (MV/m)": mesh.sample_grid(values=drive * abs(field), **grid), "Temperature rise (K)": mesh.sample_grid(values=temperature, **grid), "Index contrast": mesh.sample_grid(values=mesh.integral_weights(coefficient=index.real - 1.44) / mesh.integral_weights(), **grid)},
        metrics={"Peak ΔT (K)": values[-1], "Absorbed (W/m)": absorbed, "Removed (W/m)": (sink @ temperature).sum()},
        refinement="Intervals per axis · peak rise (K)",
        levels=levels,
        values=values,
        reference=f"Heat balance requires removal of {heater + absorbed:.6g} W/m. Feedback settled in {iteration} iterations (ΔT update {residual:.2g} K).",
        interpretation="Absorption heats the ring and bus, shifting their local index and redistributing the field. This 2D full-field Ez solve uses Gaussian boundary excitation, first-order radiation boundaries and distributed substrate cooling. Inspect mesh sensitivity before interpreting resonances.",
    )


# Each control specifies label, unit, lower bound, upper bound, step and initial value.
def _interferometer(*, voltage, length, resistance):
    """Compare electrical feedback with the positive root of a quadratic."""
    thermal = 2100.0
    slope = 0.0039
    graph = CoupledSystem(
        responses={
            "phase": lambda fields, *_: 2 * np.pi * length * 1.86e-4 * fields["rise"] / 1.55,
            "power": lambda fields, *_: voltage**2 / (resistance * (1 + slope * fields["rise"])),
            "rise": lambda fields, *_: thermal * fields["power"],
        },
        units={"power": "W", "rise": "K", "phase": "rad"},
        dependencies={"phase": {"rise": "K"}, "rise": {"power": "W"}, "power": {"rise": "K"}},
    )
    state = graph.solve(initial=dict(phase=0.0, power=0.0, rise=0.0), method="newton", atol=1e-12, rtol=1e-10)
    power, rise, phase = [float(state.fields[k]) for k in ("power", "rise", "phase")]
    drive = np.linspace(0, 5, 121)
    wave = np.linspace(1.48, 1.62, 81)[:, None]
    exact = (np.sqrt(1 + 4 * slope * thermal * drive**2 / resistance) - 1) / (2 * slope)
    output = np.cos(np.pi * length * 1.86e-4 * exact / wave) ** 2
    reference = (np.sqrt(1 + 4 * slope * thermal * voltage**2 / resistance) - 1) / (2 * slope)
    return _report(
        axes=[["Bias (V)", 0, 5], ["Wavelength (µm)", 1.48, 1.62]],
        maps={"Through power (%)": 100 * output, "Cross power (%)": 100 * (1 - output)},
        metrics={"Temperature rise (K)": rise, "Joule heat (mW)": 1000 * power, "Through (%)": 100 * np.cos(phase / 2) ** 2, "Cross (%)": 100 * np.sin(phase / 2) ** 2},
        levels=range(1, len(state.history) + 1),
        values=[max(entry.values()) for entry in state.history],
        refinement="Newton step · scaled defect",
        reference=f"Quadratic heat balance predicts {reference:.6g} K at {voltage:g} V. The two ideal outputs sum to 100%.",
        interpretation="Lumped resistive heater and ideal balanced Mach–Zehnder at 1550 nm. Rising resistance limits power. The map sweeps bias and wavelength analytically, neglecting loss and dispersion.",
    )


def _mode_converter(*, mode, contrast, phase):
    """Solve both ends of a lossless two-mode planar PEC guide."""
    levels = [8, 12, 16]
    values = []
    incident = np.array([np.sqrt(1 - mode / 100), np.sqrt(mode / 100) * np.exp(1j * np.deg2rad(phase)), 0, 0])
    for n in levels:
        mesh = rectangle_mesh(size=(2e-6, 1.2e-6), shape=(2 * n, n))
        x, y = mesh.points[mesh.cells].mean(1).T
        eps = 1 + contrast * ((abs(x - 1e-6) < 0.5e-6) & (y > 0.6e-6))
        ports = PlanarMaxwell(mesh=mesh, permittivity=eps).ports(wavelength=1e-6)
        outgoing, field = ports.excite(amplitudes=incident)
        values.append(float(100 * abs(outgoing[3]) ** 2))
    grid = dict(x=np.linspace(0, 2e-6, 161), y=np.linspace(0, 1.2e-6, 97))
    signal = mesh.sample_grid(values=field.real, **grid) + 1j * mesh.sample_grid(values=field.imag, **grid)
    report = _report(
        axes=[["x (µm)", 0, 2], ["y (µm)", 0, 1.2]],
        maps={"|Ez| (V/m)": abs(signal), "Real Ez (V/m)": signal.real},
        metrics={"Reflection (%)": 100 * np.linalg.norm(outgoing[:2]) ** 2, "Through 1 (%)": 100 * abs(outgoing[2]) ** 2, "Through 2 (%)": values[-1], "Power sum (%)": 100 * np.linalg.norm(outgoing) ** 2},
        levels=levels,
        values=values,
        refinement="Transverse intervals · through mode 2 (%)",
        reference="An empty guide preserves the mode powers in the continuum. For lossless inserts all four outgoing powers sum to 100%.",
        interpretation="Two coherent inputs share 1 W/m at 1 µm. An asymmetric dielectric couples them. Vary their phase and refine before interpreting weak conversion. These are scalar Ez channels with conducting sidewalls.",
    )
    report["scattering"] = {"real": ports.scattering.real.tolist(), "imaginary": ports.scattering.imag.tolist(), "beta": ports.beta.tolist(), "left": int(ports.left_count)}
    return report


def _circuit(*, gap, offset, weight, phase):
    """Select an interferometer path trim using a robust two-objective scan."""
    ring = Microring(radius=10e-6)
    hybrid = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    coupler = np.block([[np.zeros((2, 2)), hybrid], [hybrid, np.zeros((2, 2))]])

    def response(wave, spacing, trim):
        """Connect splitter to combiner via a ring and a phase shifter."""
        upper = ring.transfer(wavelengths=wave * 1e-9, gap=spacing * 1e-9)
        lower = np.exp(1j * np.deg2rad(trim))
        paths = np.stack(np.broadcast_arrays(upper, lower), axis=-1)
        return abs(connect_ports(scattering=[coupler, coupler], links=[(2, 4), (3, 5)], propagation=paths)[..., 2:, 0]) ** 2

    center = 1 / (1 / ring.reference + (round(ring.index * 2 * np.pi * ring.radius / ring.reference) - ring.index * 2 * np.pi * ring.radius / ring.reference) / (ring.group * 2 * np.pi * ring.radius)) * 1e9
    samples = gap + np.array([-offset, 0, offset])
    levels = [13, 61, 361]
    costs = []
    for count in levels:
        angles = np.linspace(0, 360, count)[:-1]
        ports = response(np.array([center, center + 0.12]), samples[:, None], angles[:, None, None])
        losses = 1 - np.stack((ports[:, :, 0, 0], ports[:, :, 1, 1]), axis=-1)
        front, worst, _ = robust_front(losses=losses)
        score = worst @ np.array([weight / 100, 1 - weight / 100])
        best = front[np.argmin(score[front])]
        costs.append(100 * score[best])
    waves = np.linspace(center - 0.6, center + 0.6, 401)
    trims = np.linspace(0, 360, 121)
    field = response(waves, gap, trims[:, None])
    chosen = response(waves, gap, phase)
    report = _report(
        axes=[["Wavelength (nm)", waves[0], waves[-1]], ["Phase (°)", 0, 360]],
        maps={"Bar (%)": 100 * field[..., 0], "Cross (%)": 100 * field[..., 1]},
        metrics={"Recommended (°)": angles[best], "Bar at center (%)": 100 * chosen[200, 0], "Cross at +0.12 nm (%)": 100 * chosen[240, 1], "Weighted loss (%)": costs[-1]},
        refinement="Phase samples · weighted worst loss (%)",
        levels=[n - 1 for n in levels],
        values=costs,
        reference=f"Channel centers {center:.4f} and {center + 0.12:.4f} nm. Both ideal splitters conserve power. Only the ring absorbs.",
        interpretation="Two 50:50 couplers connect a single-mode ring and a phase shifter. The optimizer maximizes bar and cross power at separate wavelengths across nominal and both gap extremes. Scores use the recommended phase. The trace uses your phase.",
    )
    report["spectrum"] = dict(wavelength_nm=waves.tolist(), through_percent=(100 * chosen[:, 0]).tolist(), drop_percent=(100 * chosen[:, 1]).tolist())
    report["front"] = [dict(phase=float(angles[i]), bar=float(100 * (1 - worst[i, 0])), cross=float(100 * (1 - worst[i, 1]))) for i in front]
    return report


def _add_drop_filter(*, radius, gap, coupling, rise):
    """Sweep a single-mode add-drop filter across wavelength and temperature."""
    ring = Microring(radius=radius * 1e-6, gap=gap * 1e-9)
    wavelengths = np.linspace(1540, 1560, 501)
    temperatures = np.linspace(0, 40, 81)
    through, drop = ring.add_drop(wavelengths=wavelengths * 1e-9, drop_coupling=coupling / 100, rise=temperatures[:, None])
    levels = [501, 2001, 8001]
    peaks = []
    for count in levels:
        scan = np.linspace(1540, 1560, count)
        tx, dx = ring.add_drop(wavelengths=scan * 1e-9, drop_coupling=coupling / 100, rise=rise)
        peaks.append(100 * np.max(abs(dx) ** 2))
    peak = np.argmax(abs(dx))
    loss = 100 * (1 - abs(tx[peak]) ** 2 - abs(dx[peak]) ** 2)
    report = _report(
        axes=[["Wavelength (nm)", 1540, 1560], ["Rise (K)", 0, 40]],
        maps={"Drop (%)": 100 * abs(drop) ** 2, "Through (%)": 100 * abs(through) ** 2},
        metrics={"Peak drop (%)": peaks[-1], "Peak (nm)": scan[peak], "Loss at peak (%)": loss, "Spacing (nm)": ring.free_spectral_range * 1e9},
        levels=levels,
        values=peaks,
        refinement="Spectral samples · peak drop (%)",
        reference=f"At {rise:g} K the two buses and internal loss share the incident power. The spacing uses group index 4.2 at 1550 nm.",
        interpretation="The map spans all temperatures. Metrics use the selected rise. Match both couplers to increase extraction. A single-mode circuit model assumes opposite buses and uniform heating. Narrow lines may need finer sampling.",
    )
    report["spectrum"] = dict(wavelength_nm=scan.tolist(), through_percent=(100 * abs(tx) ** 2).tolist(), drop_percent=(100 * abs(dx) ** 2).tolist())
    # The on-resonance response bounds any evenly sampled spectrum, even
    # when successive grids happen to miss the same narrow line.
    input_fraction = ring.coupling * np.exp(-ring.gap / ring.decay)
    attenuation = 10 ** (-ring.loss * 2 * np.pi * ring.radius / 20)
    ideal = input_fraction * coupling * attenuation / (1 - np.sqrt((1 - input_fraction) * (1 - coupling / 100)) * attenuation) ** 2
    report["reference"] += f" On resonance the model predicts {ideal:.4g}% drop."
    if peaks[-1] < 0.99 * ideal:
        report["warning"] = "Sampled peak is over 1% below the resonant value. Use a denser wavelength scan before estimating insertion loss."
    return report


def _cooler(*, power, conductivity, depth):
    """Manufactured three-dimensional thermal load with all faces held at 300 K."""
    size = np.array([400, 400, depth]) * 1e-6
    levels = [16, 32, 64]
    values = []
    exact = power * 1e9 / (conductivity * np.pi**2 * np.sum(size**-2))
    for n in levels:
        mode = np.sin(np.linspace(0, np.pi, n + 1))
        source = power * 1e9 * mode[:, None, None] * mode[None, :, None] * mode
        solver = BoxPoisson(size=size, shape=(n + 1,) * 3)
        field = solver.solve(source=source, coefficient=conductivity, boundary=300.0)
        values.append(float(field.max() - 300))
    return _report(
        axes=[["x (µm)", 0, 400], ["y (µm)", 0, 400]],
        maps={"Midplane rise (K)": field[:, :, n // 2].T - 300, "Source (GW/m³)": source[:, :, n // 2].T / 1e9},
        metrics={"Peak (K)": 300 + values[-1], "Exact rise (K)": exact, "Error (%)": 100 * abs(values[-1] / exact - 1)},
        levels=levels,
        values=values,
        refinement="Intervals per axis · peak rise (K)",
        reference="The exact peak rise is the source amplitude divided by conductivity and the sum of squared spatial wavenumbers.",
        interpretation="Homogeneous chip with a sinusoidal heat load and all faces held at 300 K. This separable case uses an implicit structured grid with lumped source density.",
    )


def _profile_integral(*, samples, coordinates):
    """Integrate a sampled profile on a one-dimensional grid."""
    return np.dot(np.diff(coordinates), (samples[1:] + samples[:-1]) / 2)


def _wake(*, reynolds, speed):
    """Compare short-window drag on three lattices at fixed Reynolds number."""
    levels = [6, 8, 10]
    values = []
    for diameter in levels:
        solution = cylinder_wake(reynolds=reynolds, diameter=diameter, speed=speed)
        values.append(solution["drag"])
    report = _report(
        axes=[["x / D", -2.95, 8.95], ["y / D", -2.95, 2.95]],
        maps={"Vorticity (1/s)": solution["frames"][-1]},
        metrics={"Mean drag coefficient": values[-1], "Reynolds number": reynolds, "Diameter (mm)": 10},
        refinement="Intervals / diameter · mean drag coefficient",
        levels=levels,
        values=values,
        reference="At Re = 3900, Lehmkuhl et al. (2013) report 3D mean drag coefficient 1.015 for an isolated cylinder. Compare the default only. This periodic array has greater blockage.",
        interpretation="Positive and negative vorticity mark opposite rotation. A planar lattice with Smagorinsky viscosity resolves unsteady motion, omitting spanwise turbulent structures.",
    )
    report["movie"] = dict(frames=solution["frames"], times=solution["times"])
    report["warning"] = "Exploratory 2D wake. Short averaging window and six-diameter spacing. Do not use for isolated-cylinder loads."
    return report


def _spiral(*, speed, radius):
    """Integrate centrifugal slip along an Archimedean spiral in a reduced Dean model."""
    angle = np.linspace(0, 4 * np.pi, 481)
    bend = 2 + angle / (2 * np.pi)
    # First-order lateral drag balance in water for a 500 kg/m³ density contrast.
    slip = 2 * 500 * (radius * 1e-6) ** 2 * (speed * 1e-3) / (9 * 1e-3) * 1e6
    levels = [12, 24, 48, 96]
    # Prescribe a weak secondary circulation at the particle height proportional to De²/Re.
    coefficient = 0.0002 * speed * 0.1 * 0.05
    values = []
    for count in levels:
        theta = np.linspace(0, 4 * np.pi, count + 1)
        local = 2 + theta / (2 * np.pi)
        values.append(_profile_integral(samples=(slip + 1000 * coefficient) * np.sqrt(1 + (1 / (2 * np.pi * local)) ** 2), coordinates=theta))
    slope = 1 / (2 * np.pi)
    primitive = np.sqrt(bend**2 + slope**2) / slope - np.arcsinh(slope / bend)
    offset = (slip + 1000 * coefficient) * (primitive - primitive[0])
    lateral = np.linspace(-50, 50, 151)[:, None]
    return _report(
        axes=[["Turns", 0, 2], ["Lateral position (µm)", -50, 50]],
        maps={"Relative particle density": np.exp(-0.5 * ((lateral - offset) / 3) ** 2), "Dean number": np.broadcast_to(speed * 0.1 * np.sqrt(0.05 / bend), (151, len(angle)))},
        metrics={"Exit shift (µm)": values[-1], "Slip contribution (µm)": slip * (primitive[-1] - primitive[0])},
        refinement="Arc intervals · shift (µm)",
        levels=levels,
        values=values,
        reference=f"Exact spiral arc integral predicts {offset[-1]:.6g} µm. At zero density contrast only the prescribed secondary drift remains.",
        interpretation="Unwrapped two-turn spiral, 100 µm hydraulic diameter. Compare bead sizes. The prescribed outward Dean drift at one height and centrifugal slip exclude lift, recirculation and wall capture.",
    )


def _sorting(*, voltage, radius, contrast):
    """Trace a narrow band of spherical cells under a constant RMS field-squared gradient."""
    gradient = 2 * voltage**2 / (100e-6) ** 3
    drift = 7.08e-10 * (radius * 1e-6) ** 2 * contrast * gradient / (3 * 1e-3)
    # Gaussian electrode envelope along a 1 mm channel at 10 mm/s.
    levels = [8, 16, 32, 64]
    values = []
    for count in levels:
        x = np.linspace(0, 1, count + 1)
        values.append(drift * 1e5 * _profile_integral(samples=np.exp(-16 * (x - 0.5) ** 2), coordinates=x))
    exact = drift * 1e5 * np.sqrt(np.pi) * erf(2) / 4
    x = np.linspace(0, 1, 321)
    y = np.linspace(-60, 60, 161)[:, None]
    track = drift * 1e5 * np.sqrt(np.pi) * (np.array([erf(4 * t - 2) for t in x]) + erf(2)) / 8
    return _report(
        axes=[["Length (mm)", 0, 1], ["Position (µm)", -60, 60]],
        maps={"Relative cell density": np.exp(-0.5 * ((y - track) / 5) ** 2), "Field² gradient (V²/m³)": np.broadcast_to(gradient * np.exp(-16 * (x - 0.5) ** 2), (161, len(x)))},
        metrics={"Deflection (µm)": values[-1], "Peak drift (µm/s)": drift * 1e6},
        refinement="Axial intervals · deflection (µm)",
        levels=levels,
        values=values,
        reference=f"Gaussian integral gives {exact:.6g} µm. Reversing the contrast reverses the sorting direction.",
        interpretation="Dipole force balances Stokes drag in water at 10 mm/s. The electrode gradient is prescribed. Ignore cell interactions and electrothermal flow.",
    )


def _flow_trap(*, power, speed):
    """Advance overdamped bead displacement in a harmonic trap."""
    stiffness = power * 0.4  # pN/µm
    drag = 6 * np.pi * 1e-3 * 1e-6 * 1e6  # pN s/µm
    equilibrium = drag * speed / stiffness
    levels = [16, 32, 64, 128]
    values = [equilibrium * (1 - (1 + 5 / n) ** (-n)) for n in levels]
    time = np.linspace(0, 5, 301)
    y = np.linspace(-0.2, 1.3, 161)[:, None]
    return _report(
        axes=[["Time (ms)", 0, 5000 * drag / stiffness], ["Downstream (µm)", -0.2, 1.3]],
        maps={"Relative bead density": np.exp(-0.5 * ((y - equilibrium * (1 - np.exp(-time))) / 0.05) ** 2)},
        metrics={"Offset (µm)": values[-1], "Relaxation (ms)": 1000 * drag / stiffness},
        refinement="Implicit steps · offset (µm)",
        levels=levels,
        values=values,
        reference=f"After five relaxation times the exact offset is {equilibrium * (1 - np.exp(-5)):.6g} µm.",
        interpretation="A 1 µm radius bead in water sees plug flow and a calibrated linear optical spring. The band shows a 50 nm observation width. This local model cannot predict escape.",
    )


def _nanothermal(*, intensity, radius):
    """Compute quasistatic dipole absorption and steady radial conduction."""
    wavelength = 532e-9
    medium = 1.33
    epsilon = -5.3 + 2.6j
    k = 2 * np.pi * medium / wavelength
    a = radius * 1e-9
    alpha = 4 * np.pi * a**3 * (epsilon - medium**2) / (epsilon + 2 * medium**2)
    alpha /= 1 - 1j * k**3 * alpha / (6 * np.pi)
    absorption = k * alpha.imag - k**4 * abs(alpha) ** 2 / (6 * np.pi)
    power = absorption * intensity * 1e9
    rise = power / (4 * np.pi * 0.6 * a)
    levels = [16, 32, 64, 128]
    values = []
    for count in levels:
        r = np.linspace(1, 10, count + 1)
        values.append(rise * (_profile_integral(samples=1 / r**2, coordinates=r) + 0.1))
    y, x = np.mgrid[-100:100:161j, -100:100:161j]
    return _report(
        axes=[["x (nm)", -100, 100], ["y (nm)", -100, 100]],
        maps={"Temperature rise (K)": rise / np.maximum(np.hypot(x, y) / radius, 1)},
        metrics={"Surface rise (K)": values[-1], "Absorbed (µW)": power * 1e6, "Absorption (nm²)": absorption * 1e18},
        refinement="Radial shells · rise (K)",
        levels=levels,
        values=values,
        reference=f"An isothermal sphere in infinite water gives P/(4πka) = {rise:.5g} K. The integral includes the analytical tail beyond ten radii.",
        interpretation="At 532 nm a lossy dipole (relative permittivity −5.3 + 2.6i) heats water. Fixed properties and negligible interfacial resistance are assumed.",
    )


def _gpu(*, power, rate):
    """Integrate bulk coolant enthalpy beneath a centrally loaded cold plate."""
    capacity = rate / 60 * 4180
    levels = [8, 16, 32, 64]
    values = []
    for count in levels:
        x = np.linspace(0, 1, count + 1)
        values.append(power * _profile_integral(samples=6 * x * (1 - x), coordinates=x) / capacity)
    y, x = np.mgrid[0:1:161j, 0:1:241j]
    bulk = 20 + power / capacity * (3 * x * x - 2 * x**3)
    wall = bulk + power * 6 * x * (1 - x) * 6 * y * (1 - y) / (0.08 * 0.06 * 6000)
    return _report(
        axes=[["Flow direction (mm)", 0, 80], ["Width (mm)", 0, 60]],
        maps={"Wall temperature (°C)": wall, "Coolant (°C)": bulk},
        metrics={"Peak wall (°C)": wall.max(), "Coolant rise (K)": values[-1]},
        refinement="Flow intervals · outlet rise (K)",
        levels=levels,
        values=values,
        reference=f"Energy balance gives a {power / capacity:.5g} K coolant rise at 20 °C inlet.",
        interpretation="A single mixed water stream carries a parabolic heat load. Fixed film coefficient 6000 W/m²K. Lateral conduction and boiling are excluded.",
    )


def _biosensor(*, index, overlap):
    """Estimate a photonic crystal defect shift using a normalized evanescent tail."""
    levels = [8, 16, 32, 64, 128]
    values = []
    factor = 1550 * overlap / 100 * (index - 1.33) / 1.33
    for count in levels:
        z = np.linspace(0, 4, count + 1)
        values.append(factor * _profile_integral(samples=2 * np.exp(-2 * z), coordinates=z))
    fraction = 1 - np.exp(-8)
    y, x = np.mgrid[1.33:1.38:151j, 1549:1564:481j]
    center = 1550 + 1550 * overlap / 100 * (y - 1.33) / 1.33 * fraction
    return _report(
        axes=[["Wavelength (nm)", 1549, 1564], ["Analyte index", 1.33, 1.38]],
        maps={"Through power (%)": 100 - 95 / (1 + ((x - center) / 0.16) ** 2)},
        metrics={"Resonance (nm)": 1550 + values[-1], "Shift (nm)": values[-1]},
        refinement="Tail intervals · shift (nm)",
        levels=levels,
        values=values,
        reference=f"Analytic exponential overlap predicts {factor * fraction:.6g} nm shift from water.",
        interpretation="First-order perturbation of a 1550 nm photonic crystal defect with a Lorentzian notch. Overlap is supplied, not calculated from a lattice.",
    )


def _bimorph(*, rise, length):
    """Integrate constant thermal curvature of a symmetric bilayer cantilever."""
    curvature = 1.5 * 12e-6 * rise / 4e-6
    span = length * 1e-6
    levels = [8, 16, 32, 64]
    values = []
    for count in levels:
        angle = curvature * span * (np.arange(count) + 0.5) / count
        values.append(1e6 * span * np.sin(angle).mean())
    y, x = np.mgrid[-50:50:101j, 0:1:251j]
    shape = 2e6 * np.sin(curvature * span * x / 2) ** 2 / curvature
    return _report(
        axes=[["Arc length (µm)", 0, length], ["Width (µm)", -50, 50]],
        maps={"Deflection (µm)": shape, "Reflected phase (rad)": np.angle(np.exp(4j * np.pi * shape / 1.55))},
        metrics={"Tip (µm)": values[-1], "Beam steering (°)": 2 * np.degrees(curvature * span)},
        refinement="Beam segments · tip (µm)",
        levels=levels,
        values=values,
        reference=f"Exact circular arc gives {shape[0, -1]:.6g} µm tip deflection. Reflection doubles the local tilt.",
        interpretation="Equal stiffness and thickness layers, total 4 µm with 12 ppm/K expansion mismatch. Uniform heating, free tip and normal incidence at 1550 nm.",
    )


_STUDIES = {
    "wake": (_wake, "Cylinder wake · 2D eddy viscosity", "Reduce Reynolds number", dict(reynolds=100), dict(reynolds=["Reynolds number", "", 100, 3900, 100, 3900], speed=["Speed", "m/s", 0.1, 2, 0.1, 1])),
    "spiral": (_spiral, "Dean-flow spiral separator", "Increase bead size", dict(radius=9), dict(speed=["Speed", "mm/s", 10, 150, 5, 80], radius=["Bead radius", "µm", 1, 10, 0.5, 4])),
    "sorting": (_sorting, "Dielectrophoretic cell sorting", "Reverse cell contrast", dict(contrast=-0.5), dict(voltage=["RMS voltage", "V", 0, 10, 0.5, 6], radius=["Cell radius", "µm", 2, 6, 0.25, 4], contrast=["Contrast", "", -0.5, 0.5, 0.05, 0.5])),
    "flow_trap": (_flow_trap, "Microfluidic optical trap", "Double the flow", dict(speed=120), dict(speed=["Speed", "µm/s", 10, 120, 5, 60], power=["Laser power", "mW", 5, 40, 1, 15])),
    "nanothermal": (_nanothermal, "Laser-heated nanoparticle", "Double irradiance", dict(intensity=1), dict(intensity=["Irradiance", "mW/µm²", 0.05, 1, 0.05, 0.5], radius=["Radius", "nm", 5, 25, 1, 15])),
    "gpu": (_gpu, "Liquid-cooled GPU heatsink", "Halve coolant flow", dict(rate=0.5), dict(rate=["Water flow", "L/min", 0.5, 3, 0.1, 1], power=["Chip power", "W", 50, 450, 10, 300])),
    "biosensor": (_biosensor, "Photonic crystal biosensor", "Increase analyte index", dict(index=1.37), dict(index=["Analyte index", "", 1.33, 1.38, 0.001, 1.34], overlap=["Modal overlap", "%", 1, 20, 0.5, 12])),
    "bimorph": (_bimorph, "Thermal MEMS mirror", "Increase heating", dict(rise=80), dict(rise=["Temperature rise", "K", 5, 100, 5, 35], length=["Mirror length", "µm", 100, 600, 10, 400])),
    "suspension": (_suspension, "Two-way suspension", "Double the force", dict(drive=20), dict(diameter=["Diameter", "µm", 2, 6, 0.25, 3], drive=["Force per particle", "pN", 0, 100, 1, 10], viscosity=["Viscosity", "mPa s", 0.5, 5, 0.1, 1])),
    "equation": (_reaction, "Custom physics · reaction–diffusion", "Double the rate", dict(rate=2), dict(rate=["Rate k", "1/s", 0, 3, 0.1, 1], diffusion=["Diffusivity", "m²/s", 0.001, 0.1, 0.001, 0.02], duration=["Duration", "s", 0.1, 2, 0.1, 1])),
    "sheath": (
        _sheath,
        "3D sheath focusing",
        "Double both sheath flows",
        dict(lower=3, upper=3),
        dict(
            sample=["Sample", "nL/s", 2, 4, 0.25, 2],
            lower=["Lower sheath", "nL/s", 0, 4, 0.25, 1.5],
            upper=["Upper sheath", "nL/s", 0, 4, 0.25, 1.5],
            diameter=["Diameter", "µm", 0.05, 8, 0.05, 1],
            wavelength=["Wavelength", "nm", 405, 850, 1, 488],
            index=["Particle index", "", 1.33, 1.8, 0.005, 1.59],
            power=["Laser power", "mW", 0.01, 10, 0.01, 1],
            aperture=["Outer angle", "°", 3, 90, 1, 15],
        ),
    ),
    "resonance": (_acoustic_cavity, "Acoustic cavity resonance", "Shorten the cavity", dict(length=500), dict(length=["Length", "mm", 460, 750, 5, 610], speed=["Sound speed", "m/s", 320, 365, 1, 342])),
    "magnet": (_magnet, "Opposed magnetic windings", "Insert a linear core", dict(permeability=8), dict(current=["Peak current density", "MA/m²", 1, 10, 0.5, 2], permeability=["Relative permeability", "", 1, 10, 1, 1])),
    "pulse": (_pulse, "Broadband pulse propagation", "Narrow the pulse", dict(width=0.45), dict(index=["Refractive index", "", 1, 3, 0.05, 1.5], width=["Pulse width", "µm", 0.35, 1.2, 0.05, 0.8])),
    "duct": (_duct, "Acoustic standing wave", "Approach resonance", dict(frequency=75), dict(frequency=["Frequency", "Hz", 15, 78, 1, 50], speed=["Sound speed", "m/s", 320, 365, 1, 340])),
    "channel": (_channel, "Laminar microchannel", "Double the flow speed", dict(velocity=2), dict(velocity=["Peak speed", "mm/s", 0.5, 4, 0.1, 1], viscosity=["Viscosity", "mPa s", 0.8, 4, 0.1, 1])),
    "trap": (_trap, "Optical tweezers", "Use 30 mW", dict(power=30), dict(power=["Laser power", "mW", 5, 150, 5, 60], radius=["Bead radius", "nm", 10, 50, 1, 40], waist=["Beam waist", "µm", 0.35, 1, 0.01, 0.55])),
    "splitter": (
        _splitter,
        "Inverse-designed splitter",
        "Target a 70/30 split",
        dict(target=70),
        dict(target=["Mode 1 target", "%", 20, 80, 1, 50], smoothing=["Filter radius", "nm", 90, 250, 10, 160], steps=["Step budget", "", 2, 20, 1, 10], tolerance=["Permittivity offset", "", 0, 0.15, 0.01, 0], fill=["Maximum fill", "%", 15, 100, 1, 100]),
    ),
    "ring": (_ring, "Thermo-optic microring", "Switch off the heater", dict(heater=0), dict(heater=["Heater", "W/m", 0, 200, 5, 100], wavelength=["Wavelength", "nm", 1450, 1650, 1, 1550], drive=["Incident field", "MV/m", 0.1, 1, 0.05, 0.5])),
    "ensemble": (_ensemble, "Nanoparticle ensemble", "Expand the array", dict(count=9, spacing=400), dict(count=["Beads", "", 1, 9, 1, 6], spacing=["Pitch", "nm", 100, 600, 10, 220], radius=["Radius", "nm", 10, 30, 1, 25])),
    "cavity": (_cavity, "Photonic crystal nanocavity", "Use six mirror pairs", dict(pairs=6), dict(pairs=["Pairs per side", "", 2, 7, 1, 4], index=["High index", "", 1.8, 2.6, 0.05, 2.1], wavelength=["Wavelength", "nm", 1450, 1650, 1, 1550])),
    "grating": (_grating, "Fiber-to-chip grating", "Misalign by 5 µm", dict(offset=5), dict(period=["Period", "nm", 590, 710, 1, 640], angle=["Fiber tilt", "°", -5, 30, 0.1, 10], offset=["Fiber offset", "µm", -10, 10, 0.1, 0])),
    "mirror": (_mirror, "MEMS deformable mirror", "Apply 40 V", dict(voltage=40), dict(voltage=["Bias", "V", 0, 40, 1, 20], gap=["Gap", "µm", 2, 5, 0.1, 2.5], thickness=["Plate thickness", "µm", 1.5, 4, 0.1, 2])),
    "separator": (_separator, "Microfluidic separator", "Set flow to 20 mm/s", dict(speed=20), dict(speed=["Speed", "mm/s", 5, 30, 1, 10], energy=["Acoustic energy", "J/m³", 0.5, 5, 0.1, 2], radius=["Large radius", "µm", 2, 5, 0.1, 3])),
    "converter": (_mode_converter, "Coherent mode converter", "Reverse the phase", dict(phase=180), dict(mode=["Input mode 2", "%", 0, 100, 1, 50], contrast=["Permittivity contrast", "", 0, 1, 0.05, 0.4], phase=["Relative phase", "°", 0, 360, 5, 0])),
    "mzi": (_interferometer, "Heated Mach–Zehnder", "Double the bias", dict(voltage=4), dict(voltage=["Bias", "V", 0, 5, 0.1, 2], length=["Arm length", "µm", 20, 500, 5, 200], resistance=["Cold resistance", "Ω", 300, 3000, 10, 1000])),
    "waveplate": (
        _waveplate,
        "Broadband polarization rotator",
        "Rotate the fast axis",
        dict(angle=25),
        dict(angle=["Fast axis", "°", 0, 90, 1, 45], thickness=["Thickness", "µm", 6, 11, 0.001, 8.6], tolerance=["Thickness tolerance", "nm", 0, 500, 5, 50], bandwidth=["Bandwidth", "nm", 20, 600, 10, 300]),
    ),
    "circuit": (_circuit, "Ring-assisted interferometer", "Increase gap uncertainty", dict(offset=40), dict(gap=["Ring gap", "nm", 60, 300, 5, 90], offset=["Gap tolerance", "nm", 0, 50, 5, 10], weight=["Bar priority", "%", 0, 100, 1, 50], phase=["Phase trim", "°", 0, 360, 1, 90])),
    "add_drop": (_add_drop_filter, "Add-drop ring filter", "Widen input gap", dict(gap=280), dict(radius=["Radius", "µm", 5, 25, 1, 10], gap=["Input gap", "nm", 50, 350, 5, 160], coupling=["Drop coupling", "%", 1, 40, 1, 5], rise=["Temperature rise", "K", 0, 40, 1, 10])),
    "cooler": (_cooler, "Cooled microchip", "Thin the chip", dict(depth=80), dict(power=["Peak source", "GW/m³", 1, 1000, 1, 250], conductivity=["Conductivity", "W/m K", 1, 200, 1, 10], depth=["Thickness", "µm", 40, 400, 5, 200])),
}


def catalog():
    """Return study controls in display units and suggested changes from defaults."""
    return {key: dict(title=title, experiment=experiment, preset=preset.copy(), controls={k: v.copy() for k, v in controls.items()}) for key, (_, title, experiment, preset, controls) in _STUDIES.items()}


def run_experiment(*, study, parameters=None):
    """Compute one study and a resolution or optimization history.

    Parameters
    ----------
    study : str
        Key from catalog().
    parameters : dict, optional
        Overrides in catalog units. Omitted controls use their defaults.

    Returns
    -------
    dict
        JSON-ready report. Map rows ascend along y and columns along x,
        sampled uniformly between inclusive axis bounds.
    """
    if not isinstance(study, str) or study not in _STUDIES:
        raise ValueError("Unknown laboratory study.")
    solve, _, _, _, controls = _STUDIES[study]
    if parameters is None:
        parameters = {}
    if study == "equation" and isinstance(parameters, dict):
        parameters = parameters.copy()
        expression = parameters.pop("expression", "k*u*(1-u)")
    if not isinstance(parameters, dict) or parameters.keys() - controls.keys():
        raise ValueError("Unknown experiment controls.")
    inputs = {}
    for key, (label, unit, low, high, step, default) in controls.items():
        value = parameters.get(key, default)
        if type(value) not in (int, float) or not low <= value <= high or (step == 1 and not unit and int(value) != value):
            raise ValueError(f"{label} must be between {low} and {high} {unit}.")
        inputs[key] = value
    if study == "equation":
        inputs["expression"] = expression
    return dict(study=study, parameters=inputs, units={k: v[1] for k, v in controls.items()}, **solve(**inputs))
