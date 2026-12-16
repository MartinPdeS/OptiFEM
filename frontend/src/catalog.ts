import { blank, example, item, Project, Kind, Material, Point } from "./model";
import { resolve } from "./parameters";
export const additions = [
  ["Three-guide array", "Photonics", "Vary the pitch and find the mode with a dark center."],
  ["Air-hole fiber", "Fibers", "Change the diameter of six holes around a doped core."],
  ["Thermal crosstalk", "Coupled", "Heat one rail and compare both optical modes."],
  ["Current bottleneck", "Coupled", "Locate Joule heating where a conducting bridge narrows."],
  ["Heat spreader", "Thermal", "Reduce the plate conductivity and watch the peak rise."],
  ["Dielectric dimer", "Electrical", "Close the gap between two high-permittivity rods."],
  ["Rib waveguide", "Photonics", "Vary the slab thickness under a raised silicon ridge."],
  ["Nitride at 780 nm", "Photonics", "Change wavelength with dispersive nitride and silica."],
  ["Trapezoidal strip", "Photonics", "Inspect confinement between sloping etched sidewalls."],
  ["Lossy overlay", "Photonics", "Set the film extinction to zero and compare Im(nₑff)."],
  ["Biaxial guide", "Photonics", "Vary the xy tensor entry and inspect polarization."],
  ["Elliptical fiber", "Fibers", "Compare two polarizations as the core becomes circular."],
  ["Graded-index fiber", "Fibers", "Inspect a parabolic index approximated by six shells."],
  ["Seven-core fiber", "Fibers", "Compare collective modes of a hexagonal core cluster."],
  ["Trench-assisted fiber", "Fibers", "Raise the depressed annulus index to remove the trench."],
  ["Push-pull modulator", "Coupled", "Reverse the bias on rails with opposite Pockels signs."],
  ["Ring-heated guide", "Coupled", "Follow a ring heater into the central guide index."],
  ["Resistive plug", "Coupled", "Compare voltage drop and heating across a resistive plug."],
  ["Thermal barrier", "Thermal", "Probe the gradient across a low-conductivity film."],
  ["Annular heater", "Thermal", "Compare the ring and center under symmetric cooling."],
  ["Convection cooling", "Thermal", "Change the top film coefficient above three hot spots."],
  ["Layered capacitor", "Electrical", "Compare voltage drops across three dielectric layers."],
  ["Dielectric shell", "Electrical", "Probe the cavity inside a high-permittivity ring."],
  ["Tilted inclusion", "Electrical", "Inspect field concentration at the tips of a diamond."],
] as const;
export const catalog = [
  ["Directional coupler", "Photonics", "Compare the two supermodes across a 200 nm gap."],
  ["Heated strip", "Coupled", "Follow Joule heating into the optical mode at 2 V."],
  ["Ring-core fiber", "Fibers", "Explore confinement in a high-index annulus."],
  ["Slot waveguide", "Photonics", "Inspect the electric field in a 100 nm silica slot."],
  ["Twin-core fiber", "Fibers", "Compare the two modes of a pair of silica cores."],
  ["Pockels strip", "Coupled", "Reverse the bias and compare the effective index."],
  ["Buried heater", "Thermal", "Trace heat from a narrow source to a cooled base."],
  ["Silicon strip", "Photonics", "Start with a 500 × 220 nm silicon core."],
  ["Dielectric inclusion", "Electrical", "Inspect field distortion around a high-ε cylinder."],
  ["Step-index fiber", "Fibers", "Probe the fundamental mode of an 8.2 µm core."],
  ["Twin heaters", "Thermal", "Compare the hot spots from two unequal sources."],
  ...additions,
  ["EME cavity", "Propagation", "Sweep cavity length and compare port powers."],
] as const;
export type ExampleName = (typeof catalog)[number][0];
export function project(name: Exclude<ExampleName, "EME cavity">): Project {
  switch (name) {
    case "Slot waveguide": {
      const p = example("Directional coupler");
      p.name = name;
      p.items.forEach((s, i) => {
        s.w = 0.24;
        s.x = i ? 0.17 : -0.17;
      });
      Object.assign(p.study, { target: 1.9, count: 1, res: 36 });
      return p;
    }
    case "Ring-core fiber":
    case "Twin-core fiber": {
      const p = example("Step-index fiber"),
        ring = name === "Ring-core fiber";
      p.name = name;
      p.w = p.h = 32;
      p.items = (ring ? [0, 0] : [-4, 4]).map((x, i) => {
        const diameter = ring ? (i ? 6 : 11) : 6;
        const core = item(p, "circle", x, 0, diameter, diameter);
        core.name = ring ? (i ? "Center" : "Annulus") : i ? "Right core" : "Left core";
        core.mat.n = ring ? (i ? 1.444 : 1.47) : 1.452;
        return core;
      });
      Object.assign(p.study, { target: ring ? 1.46 : 1.448, count: ring ? 1 : 2, res: 28 });
      return p;
    }
    case "Buried heater":
    case "Twin heaters": {
      const p = blank();
      p.name = name;
      p.physics = { optical: false, electric: "off", heat: true };
      p.w = 6;
      p.study.res = 48;
      p.items = (name === "Twin heaters" ? [-1.45, 1.45] : [0]).map((x, i) => {
        const heater = item(p, "rectangle", x, 0.68, 0.8, 0.28);
        heater.name = "Heater " + (i + 1);
        heater.mat.q = i ? 6e13 : 1.2e14;
        return heater;
      });
      return p;
    }
    case "Dielectric inclusion": {
      const p = blank();
      p.name = name;
      p.physics = { optical: false, electric: "static", heat: false };
      p.bg.eps = 1;
      const rod = item(p, "circle", 0, 0, 1.45, 1.45);
      rod.name = "Dielectric";
      rod.mat.eps = 9;
      p.items = [rod];
      p.study.res = 48;
      return p;
    }
    case "Directional coupler":
    case "Step-index fiber":
    case "Heated strip":
    case "Pockels strip":
    case "Silicon strip":
      return example(name);
    default:
      return experiment(name);
  }
}
function experiment(name: ExampleName): Project {
  const p = blank();
  p.name = name;
  p.study.res = 24;
  p.study.order = 2;
  const region = (
    label: string,
    kind: Kind,
    x: number,
    y: number,
    w: number,
    h: number,
    properties: Partial<Material>,
    points: Point[] = [],
  ) => {
    const s = item(p, kind, x, y, w, h, points);
    s.name = label;
    Object.assign(s.mat, properties);
    p.items.push(s);
    return s;
  };
  const rect = (label: string, x: number, y: number, w: number, h: number, properties: Partial<Material>) =>
    region(label, "rectangle", x, y, w, h, properties);
  const disk = (label: string, x: number, y: number, d: number, properties: Partial<Material>) =>
    region(label, "circle", x, y, d, d, properties);
  const ring = (label: string, pitch: number, d: number, n: number) => {
    for (let i = 0; i < 6; i++) {
      const angle = (i * Math.PI) / 3;
      disk(label + " " + (i + 1), pitch * Math.cos(angle), pitch * Math.sin(angle), d, { n });
    }
  };
  const category = catalog.find(([key]) => key === name)![1];
  if (category === "Fibers") {
    p.w = p.h = 32;
    p.bg.n = 1.444;
    p.study.target = 1.45;
    p.study.count = 2;
    p.study.order = 1;
    p.study.res = 36;
  } else if (category === "Thermal" || category === "Electrical") {
    p.physics = { optical: false, electric: category === "Electrical" ? "static" : "off", heat: category === "Thermal" };
    p.study.res = 48;
    p.bg.eps = 1;
  } else {
    p.w = 3.2;
    p.h = 2;
    p.study.target = 2.5;
  }
  switch (name) {
    case "Three-guide array":
      p.parameters = "width = 450 nm\ngap = 160 nm\npitch = width + gap";
      for (const i of [-1, 0, 1]) {
        rect("Rail " + (i + 2), 0, 0, 0.45, 0.22, {}).bind = { x: i === 0 ? "0 nm" : i < 0 ? "-pitch" : "pitch", w: "width" };
      }
      p.study.count = 3;
      p.study.target = 2.35;
      break;
    case "Rib waveguide":
      p.parameters = "slab = 90 nm\nheight = 220 nm";
      rect("Slab", 0, 0, p.w, 0.09, {}).bind = { y: "slab/2 - height/2", h: "slab" };
      rect("Ridge", 0, 0, 0.55, 0.22, {}).bind = { h: "height" };
      p.study.target = 2.65;
      break;
    case "Nitride at 780 nm":
      p.bg.model = "silica";
      rect("Silicon nitride", 0, 0, 0.6, 0.32, { model: "nitride" });
      Object.assign(p.study, { wavelength: 780, target: 1.85, res: 32 });
      break;
    case "Trapezoidal strip":
      region("Etched core", "polygon", 0, 0, 0.64, 0.24, {}, [
        [-0.5, -0.5],
        [0.5, -0.5],
        [0.32, 0.5],
        [-0.32, 0.5],
      ]);
      break;
    case "Lossy overlay":
      rect("Guide", 0, 0, 0.5, 0.22, {});
      rect("Absorbing film", 0, 0.14, 0.5, 0.06, { n: 2, loss: 0.035 });
      break;
    case "Biaxial guide":
      rect("Crystal", 0, 0, 0.75, 0.6, {
        n: 2.2,
        tensor: [
          [4.84, 0.26, 0],
          [0.26, 4.62, 0],
          [0, 0, 4.41],
        ],
      });
      Object.assign(p.study, { count: 2, target: 2 });
      break;
    case "Air-hole fiber":
      p.w = p.h = 22;
      p.parameters = "diameter = 2.4 µm";
      ring("Air hole", 4, 2.4, 1);
      for (const hole of p.items) hole.bind = { w: "diameter" };
      disk("Doped core", 0, 0, 4, { n: 1.47 });
      p.study.target = 1.46;
      break;
    case "Elliptical fiber":
      region("Oval core", "ellipse", 0, 0, 10, 5, { n: 1.457 });
      p.study.order = 2;
      p.study.res = 26;
      break;
    case "Graded-index fiber":
      for (let j = 6; j >= 1; j--) {
        const fraction = (j - 0.5) / 6;
        disk("Shell " + j, 0, 0, 2 * j, { n: 1.444 + 0.021 * (1 - fraction ** 2) });
      }
      p.study.target = 1.46;
      break;
    case "Seven-core fiber":
      disk("Center", 0, 0, 4.4, { n: 1.459 });
      ring("Satellite", 6, 4.4, 1.459);
      p.study.count = 4;
      p.study.target = 1.455;
      break;
    case "Trench-assisted fiber":
      disk("Depressed trench", 0, 0, 18, { n: 1.434 });
      disk("Inner cladding", 0, 0, 11, { n: 1.444 });
      disk("Core", 0, 0, 8.2, { n: 1.4507 });
      p.study.target = 1.4475;
      break;
    case "Thermal crosstalk":
      p.physics.heat = true;
      for (const x of [-0.48, 0.48]) rect(x < 0 ? "Heated rail" : "Passive rail", x, 0, 0.5, 0.22, { q: x < 0 ? 4e14 : 0 });
      p.study.count = 2;
      break;
    case "Push-pull modulator":
      p.physics.electric = "static";
      p.bc.electric[0].value = 8;
      for (const x of [-0.57, 0.57])
        rect(x < 0 ? "Positive domain" : "Negative domain", x, 0, 0.8, 0.4, { n: 2.2, eps: 28, r: x < 0 ? 30 : -30 });
      Object.assign(p.study, { count: 2, target: 1.95 });
      break;
    case "Ring-heated guide":
      p.w = p.h = 3;
      p.physics.heat = true;
      disk("Heater", 0, 0, 1.8, { n: 1.44, q: 6e13 });
      disk("Spacer", 0, 0, 1.36, { ...p.bg });
      disk("Core", 0, 0, 0.72, { n: 2.2, dn: 0.00015 });
      p.study.target = 1.9;
      break;
    case "Current bottleneck":
    case "Resistive plug":
      p.physics = { optical: false, electric: "current", heat: true };
      p.study.res = 48;
      p.bg.sigma = 0.01;
      for (const x of [-1, 1]) rect(x < 0 ? "Left contact" : "Right contact", x, 0, 1.2, 1.2, { sigma: 150 });
      rect(name === "Resistive plug" ? "Plug" : "Neck", 0, 0, 0.8, name === "Resistive plug" ? 1.2 : 0.25, {
        sigma: name === "Resistive plug" ? 8 : 150,
      });
      break;
    case "Heat spreader":
      rect("Spreader", 0, 0.35, 3.5, 0.25, { k: 120 });
      rect("Hot spot", 0, 0.625, 0.55, 0.3, { q: 2e14 });
      break;
    case "Thermal barrier":
      rect("Barrier", 0, -0.25, p.w, 0.25, { k: 0.12 });
      rect("Source", 0, 0.6, 1.6, 0.3, { q: 1e14 });
      break;
    case "Annular heater":
      p.w = p.h = 3;
      for (const face of p.bc.heat) Object.assign(face, { type: "fixed", value: 293.15 });
      disk("Heater", 0, 0, 1.9, { q: 1e14 });
      disk("Center", 0, 0, 1.25, { ...p.bg });
      break;
    case "Convection cooling":
      Object.assign(p.bc.heat[3], { type: "film", value: 1e6 });
      for (const x of [-1, 0, 1]) disk("Source " + (x + 2), x, 0.65, 0.45, { q: x === 0 ? 2e14 : 1e14 });
      break;
    case "Dielectric dimer":
      p.parameters = "diameter = 1.2 µm\ngap = 120 nm";
      for (const side of [-1, 1])
        disk(side < 0 ? "Left rod" : "Right rod", 0, 0, 1.2, { eps: 18 }).bind = {
          x: side < 0 ? "-(gap+diameter)/2" : "(gap+diameter)/2",
          w: "diameter",
        };
      break;
    case "Layered capacitor":
      rect("Oxide", -1.3, 0, 1.4, p.h, { eps: 3.9 });
      rect("High ε film", 0, 0, 1.2, p.h, { eps: 20 });
      rect("Polymer", 1.3, 0, 1.4, p.h, { eps: 2.2 });
      break;
    case "Dielectric shell":
      disk("Shell", 0, 0, 2.25, { eps: 30 });
      disk("Cavity", 0, 0, 1.65, { eps: 1 });
      break;
    case "Tilted inclusion":
      region("Diamond", "polygon", 0, 0, 2.4, 1.6, { eps: 15 }, [
        [-0.5, -0.2],
        [0, -0.5],
        [0.5, 0.2],
        [0, 0.5],
      ]);
      break;
    default:
      throw Error("Unknown example " + name);
  }
  return resolve(p);
}
