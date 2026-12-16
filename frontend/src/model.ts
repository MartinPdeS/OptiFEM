import { resolve } from "./parameters";
export type Point = [number, number];
export type Kind = "rectangle" | "ellipse" | "circle" | "polygon";
export type Tool = Kind | "select" | "pan";
export type View = "design" | "mesh" | "result";
export type Selection = number | "domain" | "physics" | "boundary" | "study" | "mesh" | "result" | "sweep";
export type Material = {
  model?: string;
  loss?: number;
  tensor?: number[][];
  n: number;
  k: number;
  dn: number;
  eps: number;
  sigma: number;
  r: number;
  q: number;
};
export type Shape = {
  bind?: Partial<Record<"x" | "y" | "w" | "h", string>>;
  locked?: boolean;
  hidden?: boolean;
  group?: string;
  kind: Kind;
  name: string;
  x: number;
  y: number;
  w: number;
  h: number;
  points: Point[];
  mat: Material;
  op: "layer" | "union" | "subtract" | "intersect";
};
type Condition = { type: "fixed" | "flux" | "free" | "film"; value: number; ambient: number };
export type Project = {
  name: string;
  parameters?: string;
  guides?: Point[];
  format: 2;
  w: number;
  h: number;
  bg: Material;
  items: Shape[];
  physics: { optical: boolean; heat: boolean; electric: "off" | "current" | "static" };
  bc: { electric: Condition[]; heat: Condition[]; left: null | "magnetic"; bottom: null | "magnetic" };
  study: { wavelength: number; target: number; res: number; order: number; count: number };
};
export type Result = {
  cells: [number, number, number][];
  labels: number[];
  points: Point[];
  fields: { name: string; unit: string; values: number[] }[];
  metrics: [string, string][];
  observables: [string, number][];
  quality: number[];
  peakBytes?: number;
  diagnostics?: { unknowns: number; residuals: number[] };
  phasors?: number[][][];
  seconds: number;
};
export type Curve = { field: string; caption: string; segments: number[][]; length: number; vertical: boolean };
export const faces = ["Left", "Right", "Bottom", "Top"];
export const color = (i: number) => ["#539fe4", "#f1a969", "#56cbb1", "#b195ed", "#e6798b", "#9ace7a"][i % 6];
export const numeric = (v: number, places = 5) => String(+v.toPrecision(places));
export const clamp = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(v, hi));
export const title = (v: string) => v[0].toUpperCase() + v.slice(1);
export function download(data: string, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([data], {
      type: name.endsWith(".json")
        ? "application/json"
        : name.endsWith(".py")
          ? "text/x-python"
          : name.endsWith(".svg")
            ? "image/svg+xml"
            : "text/csv",
    }),
  );
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 3000);
}
export function csv(data: Result) {
  const rows = ["cell,region,x_um,y_um," + data.fields.map((f) => f.name + " (" + f.unit + ")").join(",")];
  data.cells.forEach((v, i) => {
    const center = [0, 1].map((d) => v.reduce((sum, j) => sum + data.points[j][d], 0) / 3);
    rows.push([i, data.labels[i], ...center, ...data.fields.map((f) => f.values[i])].join(","));
  });
  return rows.join("\n");
}
const material = (n = 1.44) => ({ n, k: 1.4, dn: 0, eps: 3.9, sigma: 5, r: 0, q: 0 });
export function blank(): Project {
  const free = (): Condition => ({ type: "free", value: 0, ambient: 293.15 });
  const electric = faces.map(free),
    heat = faces.map(free);
  electric[0] = { ...free(), type: "fixed", value: 2 };
  electric[1].type = "fixed";
  heat[2] = { ...free(), type: "fixed", value: 293.15 };
  return {
    format: 2,
    name: "Untitled project",
    w: 4,
    h: 3,
    bg: material(),
    items: [],
    physics: { optical: true, heat: false, electric: "off" },
    bc: { electric, heat, left: null, bottom: null },
    study: { res: 24, order: 1, count: 1, wavelength: 1550, target: 0 },
  };
}
export function item(p: Project, kind: Kind, x: number, y: number, w: number, h: number, points: Point[] = []): Shape {
  let number = p.items.length + 1;
  while (p.items.some((s) => s.name === title(kind) + " " + number)) number++;
  return {
    kind,
    x,
    y,
    w,
    h,
    points,
    op: "layer",
    name: title(kind) + " " + number,
    mat: { ...material(3.48), k: 5, dn: 0.00018, sigma: 25, eps: 12 },
  };
}
export function tidyShape(p: Project, s: Shape) {
  // Avoid exposing pointer-coordinate roundoff in the dimension editor.
  for (const key of ["x", "y", "w", "h"] as const) s[key] = +numeric(s[key], 7);
  s.x = clamp(s.x, (s.w - p.w) / 2, (p.w - s.w) / 2);
  s.y = clamp(s.y, (s.h - p.h) / 2, (p.h - s.h) / 2);
  return s;
}
export function example(name: string): Project {
  const doc = blank(),
    fiber = name === "Step-index fiber",
    pair = name === "Directional coupler",
    heated = name === "Heated strip",
    pockels = name === "Pockels strip";
  doc.name = name;
  doc.w = fiber ? 50 : pair ? 2.8 : pockels ? 2.4 : 2.1;
  doc.h = fiber ? 50 : pockels ? 1.8 : 1.62;
  doc.items = (pair ? [-0.35, 0.35] : [0]).map((x, i) => {
    const s = item(
      doc,
      fiber ? "circle" : "rectangle",
      x,
      0,
      fiber ? 8.2 : pockels ? 0.8 : 0.5,
      fiber ? 8.2 : pockels ? 0.4 : 0.22,
    );
    s.name = fiber ? "Core" : pair ? "Rail " + (i + 1) : "Strip";
    if (fiber) s.mat.n = 1.4507;
    if (pockels) Object.assign(s.mat, { n: 2.2, eps: 28, r: 30 });
    return s;
  });
  if (fiber) doc.bg.n = 1.444;
  if (pockels) doc.bc.electric[0].value = 5;
  doc.physics = { optical: true, heat: heated, electric: heated ? "current" : pockels ? "static" : "off" };
  Object.assign(doc.study, { order: 2, count: pair ? 2 : 1, target: fiber ? 1.4475 : pockels ? 1.95 : 2.5 });
  return doc;
}
function validate(obj: unknown, template: unknown) {
  if (template === null) {
    if (obj !== null && obj !== "magnetic") throw Error();
    return;
  }
  if (typeof obj !== typeof template) throw Error();
  if (typeof obj === "number" && !Number.isFinite(obj)) throw Error();
  if (typeof obj === "string" && obj.length > 100) throw Error();
  if (Array.isArray(template)) {
    if (!Array.isArray(obj)) throw Error();
    if (template.length) {
      if (obj.length !== template.length) throw Error();
      obj.forEach((v, i) => validate(v, template[i]));
    }
  } else if (typeof template === "object") {
    if (!obj || typeof obj !== "object" || Object.keys(template).length !== Object.keys(obj).length) throw Error();
    for (const [key, value] of Object.entries(template)) validate((obj as Record<string, unknown>)[key], value);
  }
}
export function parse(doc: Project) {
  const scalar = (m: Material) => {
    const { model, loss, tensor, ...plain } = m;
    if (model !== undefined) validate(model, "");
    if (loss !== undefined) validate(loss, 0);
    if (tensor !== undefined)
      validate(tensor, [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ]);
    return plain;
  };
  const { parameters, guides, ...base } = doc;
  if (parameters !== undefined && (typeof parameters !== "string" || parameters.length > 4096)) throw Error();
  if (guides !== undefined) {
    if (!Array.isArray(guides) || guides.length > 50) throw Error();
    guides.forEach((v) => validate(v, [0, 0]));
  }
  validate({ ...base, bg: scalar(doc.bg) }, blank());
  if (
    doc.format !== 2 ||
    doc.w < 0.001 ||
    doc.h < 0.001 ||
    doc.w > 1e5 ||
    doc.h > 1e5 ||
    doc.items.length > 24 ||
    !["off", "static", "current"].includes(doc.physics.electric)
  )
    throw Error();
  doc.items.forEach((s, i) => {
    const { locked, hidden, bind, group, ...shape } = s;
    if (locked !== undefined) validate(locked, false);
    if (hidden !== undefined) validate(hidden, false);
    if (group !== undefined) validate(group, "");
    if (bind !== undefined) Object.values(bind).forEach((v) => validate(v, ""));
    validate({ ...shape, mat: scalar(s.mat) }, item(doc, "rectangle", 0, 0, 1, 1));
    if (
      !["rectangle", "circle", "ellipse", "polygon"].includes(s.kind) ||
      !["layer", "union", "subtract", "intersect"].includes(s.op) ||
      (!i && s.op !== "layer") ||
      s.w <= 0 ||
      s.h <= 0 ||
      s.points.length > 16
    )
      throw Error();
    if (s.kind === "polygon" && s.points.length < 3) throw Error();
    s.points.forEach((v) => validate(v, [0, 0]));
  });
  return resolve(doc);
}
export function sample(modelData: Result, p: Project, fieldIndex: number, vertical: boolean, point: Point | null): Curve {
  const field = modelData.fields[fieldIndex],
    along = vertical ? 1 : 0,
    cross = 1 - along;
  const length = along ? p.h : p.w,
    span = along ? p.w : p.h;
  const coordinate = Math.min(point?.[cross] ?? 0, span * (0.5 - 1e-10));
  const segments: number[][] = [];
  modelData.cells.forEach((cell, index) => {
    const positions = [];
    for (let i = 0; i < 3; i++) {
      const a = modelData.points[cell[i]],
        b = modelData.points[cell[(i + 1) % 3]];
      if (a[cross] > coordinate === b[cross] > coordinate) continue;
      positions.push(a[along] + ((coordinate - a[cross]) * (b[along] - a[along])) / (b[cross] - a[cross]));
    }
    // A vertex touch has zero length and would introduce a vertical spike.
    if (positions.length === 2 && Math.abs(positions[1] - positions[0]) > Number.EPSILON * length * 8)
      segments.push([Math.min(...positions), Math.max(...positions), field.values[index]]);
  });
  segments.sort((a, b) => a[0] - b[0]);
  return { segments, field: field.name, vertical, length, caption: (vertical ? "x" : "y") + " = " + numeric(coordinate) + " µm" };
}
