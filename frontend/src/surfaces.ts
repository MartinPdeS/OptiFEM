import type { Body, Vec, Volume } from "./solid";

export { interpolate } from "./tetra";

export function curvedSurface(s: Body) {
  const vertices: Vec[] = [],
    triangles: Vec[] = [];
  const sides = 96,
    sphere = s.kind === "sphere",
    bands = sphere ? 48 : 3;
  const [cx, cy, cz] = s.center,
    r = s.size[0] / 2,
    h = s.size[2] / 2;
  const ring = (row: number, col: number) => row * sides + (col % sides);
  for (let row = 0; row < bands - 1; row++) {
    const angle = sphere ? Math.PI * ((row + 1) / bands - 0.5) : 0;
    const z = sphere ? h * Math.sin(angle) : row ? h : -h;
    for (let col = 0; col < sides; col++) {
      const phi = (col * 2 * Math.PI) / sides;
      vertices.push([cx + r * Math.cos(angle) * Math.cos(phi), cy + r * Math.cos(angle) * Math.sin(phi), cz + z]);
      if (row) {
        const a = ring(row - 1, col),
          b = ring(row - 1, col + 1),
          c = ring(row, col),
          d = ring(row, col + 1);
        triangles.push([a, b, d], [a, d, c]);
      }
    }
  }
  // Shared poles keep normals continuous. Duplicate cylinder rims for sharp cap edges.
  for (const top of [false, true]) {
    const center = vertices.push([cx, cy, cz + (top ? h : -h)]) - 1;
    let start = ring(top ? bands - 2 : 0, 0);
    if (!sphere) {
      vertices.push(...vertices.slice(start, start + sides));
      start = center + 1;
    }
    for (let col = 0; col < sides; col++) {
      const a = start + col,
        b = start + ((col + 1) % sides);
      triangles.push(top ? [center, a, b] : [center, b, a]);
    }
  }
  return { vertices, triangles, rimCount: 2 * sides };
}

export function roundLayers(p: Volume) {
  const layers = p.items.filter((s) => s.op === "layer");
  return layers.filter((s) => {
    if (s.kind !== "sphere" && s.kind !== "cylinder") return false;
    const next = p.items[p.items.indexOf(s) + 1];
    if (next && next.op !== "layer") return false;
    // Overlapping groups must keep their actual masked boundaries.
    return p.items.every(
      (t) => t === s || s.center.some((x, k) => Math.abs(x - t.center[k]) >= (s.size[k] + t.size[k]) / 2 - 1e-10),
    );
  });
}
