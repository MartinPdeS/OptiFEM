import type { Project } from "./model";
export const solids: Record<string, [string, number, number, number, number[][], string]> = {
  silica: [
    "Fused silica",
    210,
    6700,
    0,
    [
      [0.6961663, 0.0684043],
      [0.4079426, 0.1162414],
      [0.8974794, 9.896161],
    ],
    "SiO2&page=Malitson",
  ],
  silicon: [
    "Silicon",
    1360,
    11000,
    0,
    [
      [10.6684293, 0.301516485],
      [0.0030434748, 1.13475115],
      [1.54133408, 1104],
    ],
    "Si&page=Salzberg",
  ],
  nitride: [
    "Si₃N₄",
    310,
    5504,
    0,
    [
      [3.0249, 0.1353406],
      [40314, 1239.842],
    ],
    "Si3N4&page=Luke",
  ],
  InP: [
    "InP",
    950,
    10000,
    6.255,
    [
      [2.316, 0.6263],
      [2.765, 32.935],
    ],
    "InP&page=Pettit",
  ],
  GaAs: [
    "GaAs",
    970,
    17000,
    4.372514,
    [
      [5.466742, 0.4431307],
      [0.0242996, 0.8746453],
      [1.957522, 36.9166],
    ],
    "GaAs&page=Skauli",
  ],
};
export function indexAt(key: string, nm: number) {
  const [name, min, max, base, terms] = solids[key];
  if (nm < min || nm > max) throw Error(name + " requires " + min + "–" + max + " nm.");
  const x = (nm / 1000) ** 2;
  return Math.sqrt(1 + base + terms.reduce((v, [b, l]) => v + (b * x) / (x - l * l), 0));
}
type Value = [number, number];
const units: Record<string, number> = { nm: 0.001, um: 1, µm: 1, mm: 1000, m: 1e6 };
export function expressions(input: string) {
  const vars = new Map<string, Value>();
  function evaluate(source: string) {
    if (source.length > 180) throw Error("Expression too long");
    const tokens = source.match(/(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?|[a-zA-Z_µ]\w*|[^\s]/g) ?? [];
    let i = 0;
    function term(level = 0): Value {
      const t = tokens[i++];
      let v: Value;
      if (t === "(") {
        v = term();
        if (tokens[i++] !== ")") throw Error("Expected )");
      } else if (t === "-" || t === "+") {
        const [a, b] = term(3);
        v = [t === "-" ? -a : a, b];
      } else if (vars.has(t)) v = vars.get(t)!;
      else if (Number.isFinite(Number(t)))
        v = Object.hasOwn(units, tokens[i]) ? [Number(t) * units[tokens[i++]], 1] : [Number(t), 0];
      else throw Error("Unknown parameter " + (t ?? ""));
      while (i < tokens.length) {
        const op = tokens[i],
          rank = op === "+" || op === "-" ? 1 : op === "*" || op === "/" ? 2 : 0;
        if (rank <= level) break;
        i++;
        const [a, b] = term(rank);
        if (rank === 1 && v[1] !== b) throw Error("Lengths and scalars cannot be added");
        v = op === "*" ? [v[0] * a, v[1] + b] : op === "/" ? [v[0] / a, v[1] - b] : [v[0] + (op === "+" ? a : -a), b];
      }
      return v;
    }
    const result = term();
    if (i !== tokens.length || !Number.isFinite(result[0])) throw Error("Invalid expression: " + source);
    return result;
  }
  for (const line of input.split("\n").filter((x) => x.trim())) {
    const match = line.match(/^\s*([A-Za-z_]\w*)\s*=\s*(.+)$/);
    if (!match || vars.has(match[1]) || Object.hasOwn(units, match[1])) throw Error("Use unique names, one per line");
    vars.set(match[1], evaluate(match[2]));
  }
  return {
    vars,
    length: (expr: string) => {
      const [v, d] = evaluate(expr);
      if (d !== 1) throw Error("Use a length, e.g. 500 nm");
      return +v.toPrecision(12);
    },
  };
}
export function resolve(p: Project) {
  const { length } = expressions(p.parameters ?? "");
  for (const s of p.items) {
    for (const k of ["x", "y", "w", "h"] as const)
      if (s.bind?.[k]) {
        s[k] = length(s.bind[k]!);
        if ((k === "w" || k === "h") && s[k] <= 0) throw Error("Lengths must be positive");
      }
    if (s.kind === "circle") s.h = s.w;
  }
  for (const m of [p.bg, ...p.items.map((s) => s.mat)]) if (m.model) m.n = indexAt(m.model, p.study.wavelength);
  return p;
}
