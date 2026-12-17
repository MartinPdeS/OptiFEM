import { Project, Point } from "./model";

export type Vec = [number, number, number];
export type Medium = { n: number; loss: number; eps: number; sigma: number; k: number; q: number };
export type Contact = "terminal" | "ground" | "sink";
export type Patch = { meshId: string; faces: Vec[] };
export type Body = {
  angle?: number;
  medium?: string;
  name: string;
  kind: "box" | "cylinder" | "sphere" | "extrusion";
  meshSize?: number;
  center: Vec;
  size: Vec;
  points: Point[];
  mat: Medium;
  op: "layer" | "union" | "subtract" | "intersect";
};
export type Volume = {
  format: 3;
  contacts?: Partial<Record<Contact, string | Patch>>;
  background?: string;
  media?: { custom?: boolean; id: string; name: string; mat: Medium; model?: string }[];
  name: string;
  size: Vec;
  grid: Vec;
  physics: "heat" | "static" | "current" | "joule" | "wave" | "scattering";
  angles?: Vec;
  waveSteps?: number;
  ramPercent?: number;
  maxMinutes?: number;
  linearSolver?: "auto" | "direct" | "iterative";
  ellipticity?: number;
  shell?: number;
  order?: number;
  bg: Medium;
  items: Body[];
  voltage: number;
  electrodes: string;
  sink: string;
  temperature: number;
  pml: number;
  wavelength: number;
};
export type Scalar = {
  quadratic?: number[];
  name: string;
  unit: string;
  values: number[];
  cellValues?: number[];
  vectors?: Vec[];
};
export type VolumeResult = {
  points: Vec[];
  meshId: string;
  linearSolve?: { method: string; iterations: number };
  sampleIds?: number[];
  localTargets?: number[];
  resources?: {
    availableMiB: number;
    budgetMiB: number;
    peakMiB: number;
    seconds: number;
    unknowns: number;
    method: string;
    warning: string | null;
    fallback: boolean;
    elapsedSeconds?: number;
  };
  peakBytes?: number;
  ratios: number[];
  cells: number[][];
  labels: number[];
  volumes: number[];
  quality: { minimum: number; median: number; aspect: number; histogram: number[]; total: number };
  fields: Scalar[];
  metrics: [string, number][];
  farField?: [number, number, number, number, number][];
  ports?: Record<string, number[]>;
};
export const physics = {
  heat: "Heat transfer",
  static: "Electrostatics",
  current: "DC conduction",
  joule: "Joule heating",
  wave: "Full-wave Maxwell",
  scattering: "Free-space scattering",
};
export const volumeCatalog = [
  ["Buried heat source", "Thermal", "Trace heat from a buried heater through a spreading plate."],
  ["Perforated bridge", "Coupled", "Inspect current crowding and Joule heating around a bore."],
  ["Dielectric sphere", "Electrical", "Find where the electric field peaks around a dielectric inclusion."],
  ["Conducting via", "Electrical", "Follow current through a vertical conducting channel."],
  ["Empty TEM guide", "Maxwell", "Check transmission through a uniform guide before adding a scatterer."],
  ["Dielectric slab", "Maxwell", "Vary the slab thickness and compare reflection and transmission."],
  ["Scattering post", "Maxwell", "Guided TEM wave along an off-center cylinder’s axis."],
  ["Broadside cylinder", "Maxwell", "Illuminate a finite cylinder from the side in free space."],
  ["Mie sphere", "Maxwell", "Compare scattering and absorption with a homogeneous sphere reference."],
  ["Blank volume", "Custom", "Start with an empty domain and build your own 3D model."],
] as const;
export const examples = volumeCatalog.map(([name]) => name);
export function body(kind: Body["kind"], size: Vec): Body {
  return {
    kind,
    name: kind[0].toUpperCase() + kind.slice(1),
    center: [0, 0, 0],
    size: kind === "sphere" ? [size[0], size[0], size[0]] : kind === "cylinder" ? [size[0], size[0], size[2]] : size,
    op: "layer",
    mat: { n: 1.5, loss: 0, k: 5, q: 0, eps: 8, sigma: 50 },
    points:
      kind === "extrusion"
        ? [
            [-0.5, -0.5],
            [0.5, -0.5],
            [0, 0.5],
          ]
        : [],
  };
}
export function preset(name: string): Volume {
  const p: Volume = {
    format: 3,
    name,
    size: [4, 3, 2],
    grid: [16, 12, 10],
    physics: "heat",
    bg: { n: 1, loss: 0, k: 1.4, q: 0, sigma: 1, eps: 1 },
    items: [],
    voltage: 2,
    electrodes: "x",
    sink: "z_min",
    temperature: 293.15,
    pml: 0,
    wavelength: 1,
  };
  switch (name) {
    case "Buried heat source": {
      const heater = body("box", [1.5, 1, 0.4]);
      heater.center = [0.25, 0, 0.4];
      heater.mat.q = 2e14;
      heater.name = "Heater";
      const plate = body("box", [3, 2, 0.2]);
      plate.center[2] = 0.1;
      plate.mat.k = 35;
      plate.name = "Spreader";
      p.items = [plate, heater];
      break;
    }
    case "Dielectric sphere":
      p.grid = [24, 18, 14];
      p.physics = "static";
      p.items = [body("sphere", [1.6, 1.6, 1.6])];
      break;
    case "Perforated bridge": {
      p.physics = "joule";
      p.bg.sigma = 0.01;
      const bridge = body("box", [4, 1.5, 0.4]);
      bridge.name = "Bridge";
      const bore = body("cylinder", [0.95, 0.95, 1]);
      bore.op = "subtract";
      bore.name = "Bore";
      p.items = [bridge, bore];
      break;
    }
    case "Conducting via":
      p.physics = "current";
      p.electrodes = "z";
      p.items = [body("cylinder", [1, 1, 2])];
      break;
    case "Broadside cylinder":
    case "Mie sphere": {
      const sphere = name === "Mie sphere";
      p.physics = "scattering";
      p.size = [1.2, 1.2, 1.2];
      p.grid = [8, 8, 8];
      p.waveSteps = 6.5;
      p.angles = [0, 0, 0];
      p.shell = 2;
      p.order = 1;
      const particle = sphere ? body("sphere", [0.4, 0.4, 0.4]) : body("cylinder", [0.4, 0.4, 0.6]);
      particle.mat.n = sphere ? 1.2 : 1.45;
      if (sphere) particle.mat.loss = 0.01;

      p.items = [particle];
      break;
    }
    case "Empty TEM guide":
    case "Dielectric slab":
    case "Scattering post":
      p.physics = "wave";
      p.size = [0.3, 0.25, 1];
      p.grid = [5, 5, 24];
      if (name === "Dielectric slab") p.items = [body("box", [0.3, 0.25, 0.25])];
      if (name === "Scattering post") {
        p.items = [body("cylinder", [0.15, 0.15, 0.25])];
        p.items[0].center[0] = 0.03;
      }
  }
  return p;
}
export function extrude(section: Project): Volume {
  if ([section.bg, ...section.items.map((s) => s.mat)].some((m) => m.tensor)) throw Error("Extrusion requires scalar indices.");
  const p = preset("Blank volume");
  p.name = section.name + " · 3D";
  p.size = [section.w, section.h, Math.max(section.w, section.h)];
  p.grid = [18, 18, 6];
  p.physics =
    section.physics.electric === "current"
      ? section.physics.heat
        ? "joule"
        : "current"
      : section.physics.electric === "static"
        ? "static"
        : section.physics.heat
          ? "heat"
          : "wave";
  if (p.physics === "wave") p.grid = [10, 10, 16];
  p.wavelength = section.study.wavelength / 1000;
  p.bg = { ...section.bg, loss: section.bg.loss ?? 0 };
  p.items = section.items.map((s) => {
    const t = body(s.kind === "circle" ? "cylinder" : s.kind === "rectangle" ? "box" : "extrusion", [
      s.w,
      s.h,
      p.size[2] * (p.physics === "wave" ? 0.5 : 1),
    ]);
    t.center = [s.x, s.y, 0];
    t.name = s.name;
    t.op = s.op;
    t.mat = { ...s.mat, loss: s.mat.loss ?? 0 };
    if (s.kind === "polygon") t.points = s.points;
    if (s.kind === "ellipse")
      t.points = Array.from({ length: 32 }, (_, i) => [Math.cos((i * Math.PI) / 16) / 2, Math.sin((i * Math.PI) / 16) / 2]);
    return t;
  });
  return p;
}
export function parseVolume(input: unknown): Volume {
  const p = input as Volume;
  const vector = (v: Vec) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  const medium = (m: Medium) => Object.keys(preset("Blank volume").bg).every((key) => Number.isFinite(m[key as keyof Medium]));
  if (
    p.media !== undefined &&
    (!Array.isArray(p.media) ||
      p.media.some(
        (m) =>
          !m ||
          (m.model !== undefined && typeof m.model !== "string") ||
          typeof m.id !== "string" ||
          typeof m.name !== "string" ||
          !medium(m.mat),
      ) ||
      new Set(p.media.map((m) => m.id)).size !== p.media.length)
  )
    throw Error("Invalid material library.");
  if (
    p.contacts !== undefined &&
    (!p.contacts ||
      typeof p.contacts !== "object" ||
      Object.values(p.contacts).some((t) =>
        typeof t === "string"
          ? !/^[xyz]_(min|max)$/.test(t)
          : !t ||
            typeof t.meshId !== "string" ||
            !Array.isArray(t.faces) ||
            !t.faces.length ||
            t.faces.some((face) => !vector(face) || face.some((v) => !Number.isInteger(v) || v < 0)),
      ))
  )
    throw Error("Invalid contacts.");
  if (
    p.format !== 3 ||
    !Object.hasOwn(physics, p.physics) ||
    typeof p.name !== "string" ||
    !vector(p.size) ||
    !vector(p.grid) ||
    (p.angles !== undefined && (!vector(p.angles) || p.angles.some((a) => Math.abs(a) > 360))) ||
    (p.ellipticity !== undefined && (!Number.isFinite(p.ellipticity) || Math.abs(p.ellipticity) > 45)) ||
    (p.linearSolver !== undefined && !["auto", "direct", "iterative"].includes(p.linearSolver)) ||
    (p.ramPercent !== undefined && (!Number.isFinite(p.ramPercent) || p.ramPercent < 5 || p.ramPercent > 80)) ||
    (p.maxMinutes !== undefined && (!Number.isFinite(p.maxMinutes) || p.maxMinutes < 0 || p.maxMinutes > 1440)) ||
    (p.waveSteps !== undefined && (!Number.isFinite(p.waveSteps) || p.waveSteps < 2 || p.waveSteps > 24)) ||
    (p.order !== undefined && ![1, 2].includes(p.order)) ||
    (p.shell !== undefined && ![2, 3, 4, 5, 6].includes(p.shell)) ||
    !medium(p.bg) ||
    !Array.isArray(p.items) ||
    p.items.length > 24 ||
    ![p.voltage, p.temperature, p.pml, p.wavelength].every(Number.isFinite) ||
    !["x", "y", "z"].includes(p.electrodes) ||
    !["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"].includes(p.sink)
  )
    throw Error("Choose a 3D Studio project.");
  for (const s of p.items)
    if (
      (s.meshSize !== undefined && (!Number.isFinite(s.meshSize) || s.meshSize < 0)) ||
      (s.angle !== undefined && (!Number.isFinite(s.angle) || Math.abs(s.angle) > 360)) ||
      !vector(s.center) ||
      !vector(s.size) ||
      !medium(s.mat) ||
      typeof s.name !== "string" ||
      !["box", "sphere", "cylinder", "extrusion"].includes(s.kind) ||
      !["layer", "union", "subtract", "intersect"].includes(s.op) ||
      !Array.isArray(s.points) ||
      (s.kind === "extrusion" && (s.points.length < 3 || s.points.length > 32)) ||
      s.points.some((pt) => !Array.isArray(pt) || pt.length !== 2 || !pt.every(Number.isFinite))
    )
      throw Error("Invalid solid.");
  return p;
}
