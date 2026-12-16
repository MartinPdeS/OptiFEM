import { blank, example, item, Project } from "./model";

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
    default:
      return example(name);
  }
}
