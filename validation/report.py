"""Build a self-contained validation report with reference and convergence data."""

import argparse
from html import escape
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import numpy as np
import OptiFEM as fem

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, default=Path("build/validation"))
parser.add_argument("--ecosystem", action="store_true", help="Run the optional cross-package references")
parser.add_argument("--baseline", type=Path, help="Compare against a previous report.json")
parser.add_argument("--benchmarks", type=Path, help="Include a scalability.py JSON file")
parser.add_argument("--busbar", action="store_true", help="Run the optional CAD busbar benchmark")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
root = Path(__file__).parent
started = perf_counter()
suite = subprocess.run([sys.executable, root / "reference_cases.py"], capture_output=True, text=True)
if not suite.stdout.strip():
    raise RuntimeError(suite.stderr)
rows = json.loads(suite.stdout)
runs = []
for case in ("Bragg X edge", "Guide transmission"):
    for level in (1, 2, 3):
        start = perf_counter()
        if case == "Bragg X edge":
            solution = fem.solve_bloch_3d(periods=[1] * 3, permittivity=np.array([1.0, 4.0])[:, None, None], wavevectors=[[0.5, 0, 0]], cutoff=level)
            value = solution.frequency[0, 0] / 299792458
            exact = np.arccos(2 / 3) / np.pi
            error = abs(value / exact - 1)
            size = 2 * (2 * level + 1) ** 3
            tolerance = (0.08, 0.03, 0.02)[level - 1]
        else:
            mesh = fem.box_mesh(size=[0.3, 0.25, 1.0], shape=(1 + 2**level, 1 + 2**level, 1 + 2 ** (level + 1)))
            solution = fem.solve_maxwell_3d(mesh=mesh, wavelength=1.0, solver="matrix_free", rtol=1e-9)
            # Compare the complex amplitude, since near-unit power alone can hide phase error.
            error = abs(solution.s21 - 1)
            value = [solution.s21.real, solution.s21.imag]
            exact = [1.0, 0.0]
            size = solution.unknowns
            tolerance = (0.07, 0.02, 0.005)[level - 1]
        runs.append(dict(case=case, level=level, unknowns=size, reference=exact, value=value, error=float(error), tolerance=tolerance, seconds=perf_counter() - start, passed=bool(error <= tolerance)))
if sys.platform != "win32":
    scales = json.loads(subprocess.check_output([sys.executable, root / "box_scaling.py"], text=True))
    for level, record in zip((32, 64, 80, 120), scales):
        runs.append(
            dict(
                case="Box peak rise (K)",
                level=level,
                unknowns=record["unknowns"],
                reference=1.0,
                value=record["peak_K"],
                error=record["max_error_K"],
                tolerance=0.84 / level**2,
                seconds=record["seconds"],
                peak_bytes=record["process_peak_bytes"],
                solver=record["solver"],
                passed=record["max_error_K"] < 0.84 / level**2,
            )
        )
for n in (8, 16, 32):
    start = perf_counter()
    mesh = fem.rectangle_mesh(size=(1.0, 1.2), shape=(n, n))
    guide = fem.PlanarMaxwell(mesh=mesh, permittivity=1).ports(wavelength=1)
    exact = np.sqrt((2 * np.pi) ** 2 - (2 * np.pi / 1.2) ** 2)
    value = float(guide.beta[1])
    error = float(abs(value / exact - 1))
    runs.append(dict(case="PEC guide mode 2 (rad/m)", level=n, unknowns=len(mesh.points), reference=float(exact), value=value, error=error, tolerance=5 / n**2, seconds=perf_counter() - start, solver="PlanarMaxwell", passed=error < 5 / n**2))
for level in (80, 160, 320):
    for reynolds, friction in [(543.496, 0.0543496), (1000.512, 0.0500256)]:
        start = perf_counter()
        mesh = fem.rectangle_mesh(size=(4, 2), shape=(5, 33))
        channel = fem.turbulent_channel(mesh=mesh, friction_reynolds=reynolds, viscosity=friction / reynolds, density=1, model="sst", intervals=level)
        value = float(channel["bulk"])
        runs.append(dict(case=f"SST channel bulk speed · Reτ {reynolds:g} (m/s)", level=level, unknowns=2 * level, reference=1.0, value=value, error=abs(1 - value), tolerance=0.025, seconds=perf_counter() - start, passed=abs(1 - value) < 0.025))
for level in (8, 16, 32):
    start = perf_counter()
    mesh = fem.rectangle_mesh(size=(1, 1), shape=(8, 8))
    model = fem.reaction_diffusion(mesh=mesh, diffusivity=0.02, reaction="k*u*(1-u)", rates={"k": 1.0})
    final = list(model.integrate(initial=0.2, times=np.linspace(0, 1, level + 1), theta=0.5))[-1]
    exact = 1 / (1 + 4 * np.exp(-1))
    value = float(final.values.mean())
    error = float(abs(value / exact - 1))
    runs.append(dict(case="Logistic concentration at 1 s", level=level, unknowns=len(mesh.points), reference=float(exact), value=value, error=error, tolerance=0.1 / level**2, seconds=perf_counter() - start, passed=error < 0.1 / level**2))
# Wang et al., Table 1. Fit only the 20 µm device at a common reference wavelength.
source_url = "https://pure.strath.ac.uk/ws/portalfiles/portal/51467231/Wang_etal_SB_2016_Subwavelength_grating_devices_in_silicon_photonics.pdf#page=9"
group = 1550e-9**2 / (2 * np.pi * 20e-6 * 7.3e-9)
measurements = []
for radius, measured in [(15, 9.8), (25, 5.8)]:
    sample = fem.Microring(radius=radius * 1e-6, width=500e-9, height=220e-9, gap=640e-9, group=group)
    prediction = sample.free_spectral_range * 1e9
    error = abs(prediction / measured - 1)
    measurements.append(dict(radius_um=radius, measured_nm=measured, prediction_nm=prediction, relative_error=error, passed=bool(error < 0.02)))
# Choose the shift from geometry alone, independent of the microphone data.
tube = []
for intervals in (48, 96, 192):
    cavity = fem.box_mesh(size=(0.61, 0.064, 0.07), shape=(intervals + 1, 4, 4))
    predicted, _, residual = fem.acoustic_resonance(space=cavity, speed=342, target=6 * 342 / (2 * 0.61))
    tube.append(dict(intervals=intervals, frequency_hz=predicted, residual=residual))
tube_reference = dict(source="https://www.acs.psu.edu/drussell/publications/hologram-ajp-3.pdf#page=2", observed_hz=1698, resolution_hz=2, limit=0.015, levels=tube)
tube_reference["passed"] = abs(predicted / 1698 - 1) < 0.015 and abs(tube[-2]["frequency_hz"] / predicted - 1) < 0.002
external = {}
if args.ecosystem:
    for name in ("compare", "optical_ecosystem", "packing", "suspension"):
        check = subprocess.run([sys.executable, root / (name + ".py")], text=True, capture_output=True)
        external[name] = dict(passed=check.returncode == 0, log=check.stdout + check.stderr)
focusing = []
for level in range(3):
    start = perf_counter()
    trial = fem.sheath_study(sample_rate=2e-12, sheath_rates=[2e-12, 2e-12], level=level)
    focusing.append(
        dict(tetrahedra=len(trial["mesh"].cells), pressure_pa=float(trial["pressures"][0] - trial["pressures"][1]), span_um=None if trial["width"] is None else float(trial["width"] * 1e6), detected=len(trial["events"]["time"]), imbalance=float(trial["imbalance"]), seconds=perf_counter() - start)
    )
focus_ok = all(row["detected"] == 27 and row["imbalance"] < 1e-8 for row in focusing) and abs(focusing[2]["span_um"] - focusing[1]["span_um"]) < 0.05 * focusing[2]["span_um"]
scaling = subprocess.run([sys.executable, root / "accuracy_scaling.py"], capture_output=True, text=True)
if not scaling.stdout.strip():
    raise RuntimeError(scaling.stderr)
accuracy = json.loads(scaling.stdout)
manufactured = subprocess.run([sys.executable, root / "manufactured.py"], capture_output=True, text=True)
if not manufactured.stdout.strip():
    raise RuntimeError(manufactured.stderr)
loads = json.loads(manufactured.stdout)
passed = manufactured.returncode == 0 and scaling.returncode == 0 and focus_ok and tube_reference["passed"] and suite.returncode == 0 and all(r["passed"] for r in rows + runs + measurements + list(external.values()))
report = dict(
    accuracy_scaling=accuracy,
    manufactured=loads,
    focusing=focusing,
    focusing_passed=focus_ok,
    acoustic_experiment=tube_reference,
    experiment=dict(source=source_url, calibration_radius_um=20, calibration_nm=7.3, limit=0.02, holdouts=measurements),
    version=fem.__version__,
    platform=platform.platform(),
    python=platform.python_version(),
    numpy=np.__version__,
    references=rows,
    convergence=runs,
    external=external,
    passed=passed,
    seconds=perf_counter() - started,
)
baseline = json.loads(args.baseline.read_text()) if args.baseline else {}
previous = {(r["case"], r["level"]): r["error"] for r in baseline.get("convergence", [])}
(args.output / "references.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
if args.busbar:
    benchmark = subprocess.run([sys.executable, root / "busbar.py"], capture_output=True, text=True, check=True)
    report["busbar"] = json.loads(benchmark.stdout)
if args.benchmarks:
    report["benchmarks"] = json.loads(args.benchmarks.read_text())
(args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
html = [
    """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>OptiFEM validation</title><style>
body{max-width:980px;margin:3vw auto;background:#101823;color:#e3edf8;font:15px system-ui;padding:1rem}
section,details{background:#182435;border-radius:10px;padding:1rem;margin:1rem 0;overflow:auto}
summary{cursor:pointer}h2,a,strong{color:#7ed9f6}table{width:100%;text-align:right;font-size:14px}
td,th{padding:.45rem;border-bottom:1px solid #354664}td:first-child,th:first-child{text-align:left}
pre{white-space:pre-wrap}meter{width:100%;min-width:60px}b{color:#fcaf67}</style>""",
    f"<h1>OptiFEM {fem.__version__} · {'Pass' if passed else 'Failure'}</h1>",
    f"<p>{escape(platform.platform())} · Python {platform.python_version()} · NumPy {np.__version__} · <a href='report.json'>Raw data</a></p>",
    "<h2>Convergence</h2>Bars show the share of the allowed error. Δ compares absolute error against the supplied baseline.",
]
for case in dict.fromkeys(r["case"] for r in runs):
    html.append(f"<section><strong>{case}</strong><table><tr><th>Level<th>DOFs<th>Value<th>Reference<th>Error<th>Limit<th>Budget<th>Δ<th>Seconds<th>Peak MiB")
    for row in (r for r in runs if r["case"] == case):
        level, error, limit = row["level"], row["error"], row["tolerance"]
        change = f"{error - previous[case, level]:+.2e}" if (case, level) in previous else "—"
        peak = round(row["peak_bytes"] / 2**20, 1) if "peak_bytes" in row else "—"
        measured = escape(str(row["value"]))
        reference = escape(str(row["reference"]))
        html.append(f"<tr><td>{level}<td>{row['unknowns']}<td>{measured}<td>{reference}<td>{error:.3%}<td>{limit:.2%}<td><meter value='{error / limit}'></meter>{'' if row['passed'] else '<b>Failed</b>'}<td>{change}<td>{row['seconds']:.3f}<td>{peak}")
    html.append("</table></section>")
html.append(
    f"<h2>3D sheath focusing · {'Pass' if focus_ok else 'Failure'}</h2><section>Each inlet supplies 2 nL/s. Require 27 crossings at 225 µm, relative flow imbalance below 1e-8 and a span change below 5% of the finest span on the last refinement. These checks test numerical consistency. They do not establish experimental accuracy.<table><tr><th>Tetrahedra<th>Detected<th>Span (µm)<th>Pressure drop (Pa)<th>Imbalance<th>Time (s)"
)
for row in focusing:
    span = "Incomplete" if row["span_um"] is None else format(row["span_um"], ".3f")
    html.append(f"<tr><td>{row['tetrahedra']}<td>{row['detected']}<td>{span}<td>{row['pressure_pa']:.4f}<td>{row['imbalance']:.2g}<td>{row['seconds']:.3f}")
html.append("</table></section>")
html.append("<h2>Screened Poisson · 100 manufactured problems</h2><p>Four boundary combinations and 25 independent spatial loads per combination. D fixes both faces along an axis. N insulates them. Times cover all 100 solves at that resolution. Peak memory is the process high-water mark.</p>")
for boundary in ("DD", "DN", "ND", "NN"):
    html.append(f"<section><strong>{boundary}</strong><table><tr><th>Intervals<th>Worst relative error<th>Worst residual<th>Batch seconds<th>Peak MiB")
    series = []
    for level in (32, 64, 128):
        group = [r for r in loads if r["boundary"] == boundary and r["subdivisions"] == level]
        series.append(max(r["error"] for r in group))
        peak = round(group[0]["peak_bytes"] / 2**20, 1) if group[0]["peak_bytes"] else "—"
        html.append(f"<tr><td>{level}<td>{series[-1]:.3%}<td>{max(r['residual'] for r in group):.2e}<td>{group[0]['batch_seconds']:.3f}<td>{peak}")
    points = " ".join(f"{20 + 120 * i},{95 - 85 * value / max(series)}" for i, value in enumerate(series))
    html.append(f'</table><svg viewBox="0 0 280 100" width="280" role="img" aria-label="Worst error by refinement"><polyline fill="none" stroke="#7ed9f6" stroke-width="3" points="{points}"/></svg></section>')
html.append(f"<h2>{len(rows)} reference checks</h2>")
for family in dict.fromkeys(r["problem"] for r in rows):
    group = [r for r in rows if r["problem"] == family]
    html.append(f"<details><summary>{escape(family)} · {sum(r['passed'] for r in group)}/{len(group)} passed</summary><table><tr><th>Parameter<th>Value<th>Reference<th>Relative error<th>Limit")
    for row in group:
        html.append(f"<tr><td>{escape(str(row['parameter']))}<td>{row['value']:.7g}<td>{row['reference']:.7g}<td>{row['relative_error']:.3g}<td>{row['tolerance']:.3g}")
    html.append("</table></details>")
html.append(f"""<h2>Closed tube · sixth longitudinal mode</h2><section>
<a href="{tube_reference["source"]}">Russell, Parker and Hughes, Fig. 3</a> · 1698 Hz, swept-sine resolution ±2 Hz.
Rigid 610 × 64 × 70 mm box, 342 m/s. Acceptance requires a frequency difference below 1.5% and final axial mesh change below 0.2%.
The measurement resolution is separate from the engineering tolerance.
<table><tr><th>Intervals<th>Predicted Hz<th>Difference (Hz)<th>Relative residual""")
for record in tube:
    html.append(f"""<tr><td>{record["intervals"]}<td>{record["frequency_hz"]:.3f}<td>{record["frequency_hz"] - 1698:+.3f}<td>{record["residual"]:.2e}""")
html.append("</table></section>")
if args.busbar:
    html.append(
        "<h2>Perforated copper busbar</h2><section>10 mV between 300 K terminals. Peak RSS includes previous meshes. The volume and heat balance checks are independent of run time.<table><tr><th>Spacing mm<th>Tetrahedra<th>Mesh s<th>Solve s<th>Peak MiB<th>Power W<th>Peak K<th>Balance defect"
    )
    for record in report["busbar"]:
        html.append(f"""<tr><td>{record["spacing_mm"]}<td>{record["tetrahedra"]}<td>{record["mesh_seconds"]:.3f}<td>{record["solve_seconds"]:.3f}<td>{record["peak_rss_mib"] or "—"}<td>{record["power_W"]:.5f}<td>{record["temperature_K"]:.5f}<td>{record["heat_balance"]:.2e}""")
    html.append("</table></section>")
html.append("<h2>Accuracy and scaling</h2><section>Layered heat uses an implicit structured grid. Silicon TE0 uses vector triangles. Solve time excludes mesh setup. Peak memory includes the interpreter.<table><tr><th>Case<th>Elements<th>Absolute error<th>Limit<th>Order<th>Seconds<th>Peak MiB")
for sample in accuracy["records"]:
    order = round(sample["order"], 2) if "order" in sample else "—"
    peak = round(sample["peak_mib"], 1) if sample["peak_mib"] is not None else "—"
    html.append(f"<tr><td>{escape(sample['problem'])}<td>{sample['elements']:,}<td>{sample['error']:.3g} {sample['unit']}<td>{sample['limit']:.3g}<td>{order}<td>{sample['seconds']:.3g}<td>{peak}")
html.append("</table></section>")
if args.benchmarks:
    html.append("<h2>Solver benchmarks</h2><section><table><tr><th>Method<th>Tetrahedra<th>Median s<th>Peak MiB")
    for name, row in report["benchmarks"]["results"].items():
        html.append(f"<tr><td>{escape(name)}<td>{int(row['tetrahedra'])}<td>{float(row['quartiles_seconds'][1]):.4g}<td>{round(row['peak_rss_mib'], 1) if row['peak_rss_mib'] else '—'}")
    html.append("</table></section>")
html.append(
    f'<h2>Measured subwavelength ring spacing</h2><section><a href="{source_url}">Wang et al., Table 1</a> · 20 µm calibration (7.3 nm). Two held-out radii, 2% engineering tolerance. Tests constant group index scaling only, excluding loss and Q.<table><tr><th>Radius (µm)<th>Measured (nm)<th>Predicted (nm)<th>Error'
)
for item in measurements:
    html.append(f"<tr><td>{item['radius_um']}<td>{item['measured_nm']}<td>{item['prediction_nm']:.4f}<td>{item['relative_error']:.3%}")
html.append("</table></section>")
html.append("<h2>Optional package comparisons</h2>")
if not external:
    html.append("Skipped · run with --ecosystem to include.")
if "suspension" in external:
    html.append("<p><strong>Exploratory suspension study.</strong> The transfer check tests conserved heating. The optical balance defect varies nonmonotonically across meshes. Temperature accuracy remains unverified.</p>")
for name, check in external.items():
    html.append(f"<details><summary>{name} · {'Pass' if check['passed'] else 'Failure'}</summary><pre>{escape(check['log'])}</pre></details>")
(args.output / "index.html").write_text("\n".join(html), encoding="utf-8")
print(args.output / "index.html")
if not passed:
    raise SystemExit("Validation failed. Inspect report.json.")
