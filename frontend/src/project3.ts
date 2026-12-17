import { Volume, VolumeResult, Vec, Medium, Contact, Scalar } from "./solid";
import { indexAt, solids } from "./parameters";
import type { Mode } from "./modes";
import { interpolate } from "./tetra";
export type Run = { id: number; project: Volume; data: VolumeResult; time: string };
export type Issue = { mode: Mode; message: string; item?: number };
export const faces = { x_min: "−X", x_max: "+X", y_min: "−Y", y_max: "+Y", z_min: "−Z", z_max: "+Z" };
export const contactNames = { terminal: "Terminal", ground: "Ground", sink: "Heat sink" };
export const materialId = (p: Volume, i: number) => (i < 0 ? p.background : p.items[i]?.medium);
export function assign(p: Volume, i: number, id: string) {
  // A local constant starts with the evaluated properties of the current selection.
  if (!id) {
    id = crypto.randomUUID();
    const mat = i < 0 ? p.bg : p.items[i].mat;
    p.media!.push({ id, custom: true, name: (i < 0 ? "Background" : p.items[i].name) + " (custom)", mat: { ...mat, q: 0 } });
  }
  const source = p.media?.find((m) => m.id === id);
  if (!source) return;
  const mat = i < 0 ? p.bg : p.items[i].mat;
  // A volumetric heat source belongs to its region.
  Object.assign(mat, source.mat, { q: mat.q });
  if (i < 0) p.background = id;
  else p.items[i].medium = id;
}
export function wavelengthGrid(p: Volume, steps: number): Vec {
  // Resolve the host on the base grid. The mesher additionally applies
  // material wavelength and curvature limits inside the physical volume.
  return p.size.map((length) => Math.max(2, Math.ceil((length * p.bg.n * steps) / p.wavelength - 1e-10))) as Vec;
}
export function prepare(input: Volume): Volume {
  const p = structuredClone(input);
  p.media ??= [];
  for (const m of p.media)
    if (m.model && Object.hasOwn(solids, m.model)) {
      const [, low, high] = solids[m.model];
      if (p.wavelength * 1000 >= low && p.wavelength * 1000 <= high) m.mat.n = indexAt(m.model, p.wavelength * 1000);
    }
  for (let i = -1; i < p.items.length; i++) {
    const mat = i < 0 ? p.bg : p.items[i].mat;
    let id = materialId(p, i);
    if (!p.media.find((m) => m.id === id)) {
      id = crypto.randomUUID();
      p.media.push({ id, name: i < 0 ? "Background" : p.items[i].name + " material", mat: { ...mat, q: 0 } });
    }
    assign(p, i, id!);
  }
  if (p.physics === "scattering" && p.waveSteps) p.grid = wavelengthGrid(p, p.waveSteps);
  const assignments = [p.background, ...p.items.map((s) => s.medium)];
  p.media = p.media.filter((m) => {
    if (!m.custom) return true;
    const uses = assignments.filter((id) => id === m.id).length;
    if (uses > 1 || m.model) delete m.custom;
    return uses > 0;
  });
  return p;
}

export const meshLimit = (message: string) =>
  /Mesh preview (needs|exceeds)|RAM estimate|Estimated solve .*budget|Reduce mesh intervals or increase local spacing|Reduce the mesh to .*bricks/.test(
    message,
  );

export function* meshCandidates(p: Volume) {
  // Probe real meshes because interface planes and local refinements change the final element count.
  const wave = p.physics === "wave";
  const seen = new Set([JSON.stringify([p.grid, p.items.map((s) => s.meshSize)])]);
  for (const [scale, floor] of [
    [1, 0.6],
    [1, 1],
    [0.8, 0],
    [0.8, 1],
    [0.6, 1],
    [0.4, 1],
    [0.25, 1],
    [0.1, 1],
    [0, 1],
  ]) {
    const next = structuredClone(p);
    delete next.waveSteps;
    next.grid = p.grid.map((n, i) => {
      // Keep PML thickness and port resolution fixed.
      if (wave && i === 2) return n;
      return Math.max(2, Math.floor(n * scale));
    }) as Vec;
    if (validate(next).some((issue) => issue.mode === "Mesh")) continue;
    const spacing = Math.max(...p.size.map((v, i) => v / next.grid[i]));
    for (const body of next.items) {
      if (!floor || (!body.meshSize && body.kind === "box" && !body.angle)) continue;
      body.meshSize = Math.max(body.meshSize || 0, +(spacing * floor).toPrecision(10));
    }
    const key = JSON.stringify([next.grid, next.items.map((s) => s.meshSize)]);
    if (!seen.has(key)) {
      seen.add(key);
      yield next;
    }
  }
}
export function boundary(p: Volume, key: Contact) {
  return p.contacts?.[key] ?? (key === "sink" ? p.sink : p.electrodes + (key === "ground" ? "_max" : "_min"));
}
export function contacts(p: Volume): Contact[] {
  const keys: Contact[] = [];
  if (["joule", "current", "static"].includes(p.physics)) keys.push("terminal", "ground");
  if (["joule", "heat"].includes(p.physics)) keys.push("sink");
  return keys;
}
export function validate(p: Volume, r?: VolumeResult | null) {
  const issues: Issue[] = [];
  if (p.size.some((v) => v < 0.001 || v > 10000))
    issues.push({ mode: "Geometry", message: "Check domain dimensions.", item: -1 });
  if (p.items.length && p.items[0].op !== "layer")
    issues.push({ mode: "Geometry", message: "Start with a material layer.", item: 0 });
  p.items.forEach((s, i) => {
    const a = ((s.angle ?? 0) * Math.PI) / 180;
    const dims = [
      Math.abs(Math.cos(a)) * s.size[0] + Math.abs(Math.sin(a)) * s.size[1],
      Math.abs(Math.sin(a)) * s.size[0] + Math.abs(Math.cos(a)) * s.size[1],
      s.size[2],
    ];
    if (s.center.some((v, k) => Math.abs(v) * 2 + dims[k] > p.size[k] + 1e-10))
      issues.push({ mode: "Geometry", message: s.name + " exceeds domain.", item: i });
    else if (p.physics === "scattering" && s.center.some((v, k) => Math.abs(v) * 2 + dims[k] >= p.size[k]))
      issues.push({ mode: "Geometry", message: "Leave background around " + s.name + " on all six sides.", item: i });
  });
  for (let i = -1; i < p.items.length; i++) {
    if (i >= 0 && p.items[i].op !== "layer") continue;
    const m = p.media?.find((m) => m.id === materialId(p, i));
    if (!m) continue;
    const model = m.model && Object.hasOwn(solids, m.model) ? solids[m.model] : null;
    if (
      (p.physics === "wave" || p.physics === "scattering") &&
      model &&
      (p.wavelength * 1000 < model[1] || p.wavelength * 1000 > model[2])
    )
      issues.push({ mode: "Materials", message: m.name + " needs " + model[1] + "–" + model[2] + " nm.", item: i });
    const required: (keyof Medium)[] =
      p.physics === "joule"
        ? ["k", "sigma"]
        : p.physics === "heat"
          ? ["k"]
          : p.physics === "wave" || p.physics === "scattering"
            ? ["n"]
            : p.physics === "static"
              ? ["eps"]
              : ["sigma"];
    if (required.some((k) => m.mat[k] <= 0))
      issues.push({ mode: "Materials", message: "Check " + m.name + " properties.", item: i });
  }
  if (p.physics === "scattering") {
    if (p.bg.loss !== 0) issues.push({ mode: "Materials", message: "Scattering needs a lossless background.", item: -1 });
  }
  if (p.physics === "wave" && p.bg.loss !== 0)
    issues.push({ mode: "Materials", message: "Ports need a lossless background.", item: -1 });
  if (
    p.physics !== "scattering" &&
    p.grid[0] * p.grid[1] * (p.grid[2] + (p.physics === "wave" ? p.pml : 0)) > (p.physics === "wave" ? 2000 : 12000)
  )
    issues.push({ mode: "Mesh", message: "Reduce base intervals." });
  for (const key of contacts(p)) {
    const b = boundary(p, key);
    if (r && typeof b !== "string" && b.meshId !== r.meshId)
      issues.push({ mode: "Physics", message: "Reselect " + contactNames[key] + " after remeshing." });
  }
  if (
    contacts(p).includes("terminal") &&
    typeof boundary(p, "terminal") === "string" &&
    typeof boundary(p, "ground") === "string" &&
    (boundary(p, "terminal") === boundary(p, "ground") || String(boundary(p, "terminal"))[0] !== String(boundary(p, "ground"))[0])
  )
    issues.push({ mode: "Physics", message: "Biased and grounded planes share an edge." });
  return issues;
}
export function difference(current: Run, reference: Run, f: Scalar): Scalar | undefined {
  const other = reference.data.fields.find((g) => g.name === f.name && g.unit === f.unit);
  if (!other || current.project.size.some((s, k) => s !== reference.project.size[k])) return;
  const values = current.data.points.map((pt, i) => f.values[i] - interpolate(reference.data, other.values, pt));
  if (values.some((v) => !Number.isFinite(v))) return;
  return { name: "Δ " + f.name, unit: f.unit, values };
}
export function exterior(r: VolumeResult, label: number) {
  const table = new Map<number, Vec>();
  const n = r.points.length;
  r.cells.forEach((tet, i) => {
    if (label && r.labels[i] !== label) return;
    for (let d = 0; d < 4; d++) {
      const face = tet.filter((_, k) => k !== d).sort((a, b) => a - b) as Vec;
      const key = (face[0] * n + face[1]) * n + face[2];
      if (!table.delete(key)) table.set(key, face);
    }
  });
  return [...table.values()];
}

export function rescaleGrid(p: Volume, grid: Vec) {
  const factor = Math.cbrt(p.grid.reduce((v, n, i) => (v * n) / grid[i], 1));
  if (factor !== 1)
    for (const item of p.items) if (item.meshSize) item.meshSize = Math.min(1e4, +(item.meshSize * factor).toPrecision(12));
  delete p.waveSteps;
  p.grid = grid;
}

export function meshSeries(runs: Run[], selected: Run) {
  const key = (run: Run) =>
    JSON.stringify(run.project, (k, v) => {
      if (k === "grid" && run.project.physics === "wave" && run.project.pml) return v[2];
      return k === "grid" || k === "waveSteps" || k === "ramPercent" || k === "maxMinutes" || k === "meshSize" ? undefined : v;
    });
  const target = key(selected);
  const unique = new Map<string, Run>();
  for (const run of [...runs, selected])
    if (key(run) === target && (!unique.has(run.data.meshId) || run === selected)) unique.set(run.data.meshId, run);
  return [...unique.values()].sort((a, b) => a.data.cells.length - b.data.cells.length);
}
export const peakLabel = (field: Scalar) =>
  "Peak " + (field.name.startsWith("|") ? field.name : "|" + field.name + "|") + " (" + field.unit + ")";
export function convergenceRows(runs: Run[], quantity: string) {
  let previous: number | undefined;
  return runs.map((run) => {
    const f = run.data.fields.find((f) => peakLabel(f) === quantity);
    const value = f
      ? (f.cellValues ?? f.values).reduce((a, v) => Math.max(a, Math.abs(v)), 0)
      : run.data.metrics.find(([name]) => name === quantity)![1];
    const change = previous === undefined ? undefined : Math.abs(value - previous);
    const percent = previous === undefined || previous === 0 ? undefined : (100 * change!) / Math.abs(previous);
    previous = value;
    return { id: run.id, count: run.data.cells.length, value, change, percent };
  });
}

// Test both refinement steps and all three independently computed areas.
// Stability of a single quantity can hide unresolved absorption or radiation.
export function scatteringCheck(series: Run[]) {
  if (series.length < 3) return;
  const recent = series.slice(-3);
  const areas = recent.map((run) => run.data.metrics.slice(0, 4).map(([, value]) => value));
  if (areas.some((row) => row.length !== 4)) return;
  const changes = areas.slice(1).map((row, i) =>
    Math.max(
      ...row.slice(0, 3).map((v, j) => {
        const previous = areas[i][j];
        if (previous === v) return 0;
        return previous === 0 ? 100 : (100 * Math.abs(v - previous)) / Math.abs(previous);
      }),
    ),
  );
  const mismatch = areas[2][3];
  const distinct =
    recent[0].data.cells.length < recent[1].data.cells.length && recent[1].data.cells.length < recent[2].data.cells.length;
  return { changes, mismatch, stable: distinct && Math.max(...changes, mismatch) <= 3 };
}
