import type { Vec, VolumeResult, Scalar } from "./solid";

type Mesh = Pick<VolumeResult, "points" | "cells">;
const difference = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec, b: Vec): Vec => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function buildIndex({ points, cells }: Mesh) {
  const n = Math.max(2, Math.ceil(Math.cbrt(cells.length / 6)));
  const bins: number[][] = Array.from({ length: n ** 3 }, () => []);
  const low = [Infinity, Infinity, Infinity],
    high = [-Infinity, -Infinity, -Infinity];
  for (const point of points)
    for (let k = 0; k < 3; k++) {
      low[k] = Math.min(low[k], point[k]);
      high[k] = Math.max(high[k], point[k]);
    }
  const bin = (x: number, k: number) => Math.min(n - 1, Math.max(0, Math.floor((n * (x - low[k])) / (high[k] - low[k]))));
  const rows = new Float64Array(9 * cells.length);
  cells.forEach((cell, i) => {
    const [a, b, c, d] = cell.map((j) => points[j]);
    const u = difference(b, a),
      v = difference(c, a),
      w = difference(d, a);
    const normals = [cross(v, w), cross(w, u), cross(u, v)];
    const determinant = dot(u, normals[0]);
    for (let k = 0; k < 3; k++) {
      for (let j = 0; j < 3; j++) rows[9 * i + k * 3 + j] = normals[k][j] / determinant;
    }
    const start = [0, 1, 2].map((k) => bin(Math.min(a[k], b[k], c[k], d[k]), k));
    const end = [0, 1, 2].map((k) => bin(Math.max(a[k], b[k], c[k], d[k]), k));
    for (let x = start[0]; x <= end[0]; x++)
      for (let y = start[1]; y <= end[1]; y++) for (let z = start[2]; z <= end[2]; z++) bins[(x * n + y) * n + z].push(i);
  });
  return (pt: Vec) => {
    const candidates = bins[(bin(pt[0], 0) * n + bin(pt[1], 1)) * n + bin(pt[2], 2)];
    for (const i of candidates) {
      const nodes = cells[i],
        origin = points[nodes[0]];
      const x = pt[0] - origin[0],
        y = pt[1] - origin[1],
        z = pt[2] - origin[2];
      const project = (offset: number) => rows[offset] * x + rows[offset + 1] * y + rows[offset + 2] * z;
      const b = project(i * 9),
        c = project(i * 9 + 3),
        d = project(i * 9 + 6),
        a = 1 - b - c - d;
      if (Math.min(a, b, c, d) >= -1e-8) return { cell: i, nodes, weights: [a, b, c, d] };
    }
  };
}
const indices = new WeakMap<Mesh, ReturnType<typeof buildIndex>>();
export function locate(mesh: Mesh, pt: Vec) {
  let index = indices.get(mesh);
  if (!index) {
    index = buildIndex(mesh);
    indices.set(mesh, index);
  }
  return index(pt);
}
type CornerValue = {
  (cell: number, node: number): number;
  evaluate?: (cell: number, weights: number[]) => number;
};
export type DisplayField = Scalar & { corner?: CornerValue; limits: [number, number] };

export function displayField(mesh: VolumeResult, field: Scalar, mode: string): DisplayField {
  const samples = field.cellValues;
  let corner: CornerValue | undefined;
  let values: Iterable<number> = field.values;
  if (mode === "quadratic" && field.quadratic && mesh.sampleIds) {
    const ids = mesh.sampleIds,
      magnitudes = field.quadratic;
    values = magnitudes;
    corner = (cell, node) => magnitudes[ids[cell * 10 + mesh.cells[cell].indexOf(node)]];
    corner.evaluate = (cell, w) => {
      let sum = 0,
        edge = 4;
      for (let i = 0; i < 4; i++) {
        sum += w[i] * (2 * w[i] - 1) * magnitudes[ids[cell * 10 + i]];
        for (let j = i + 1; j < 4; j++) sum += 4 * w[i] * w[j] * magnitudes[ids[cell * 10 + edge++]];
      }
      return Math.max(0, sum);
    };
  } else if (samples && mode === "raw") {
    corner = (cell) => samples[cell];
    values = samples;
  } else if (samples && mode === "material") {
    // Each side of an interface has its own projection at a shared vertex.
    const count = mesh.points.length;
    const sums = new Map<number, number>(),
      weights = new Map<number, number>();
    mesh.cells.forEach((nodes, i) => {
      const volume = mesh.volumes[i];
      for (const node of nodes) {
        const id = mesh.labels[i] * count + node;
        sums.set(id, (sums.get(id) ?? 0) + samples[i] * volume);
        weights.set(id, (weights.get(id) ?? 0) + volume);
      }
    });
    for (const [id, sum] of sums) sums.set(id, sum / weights.get(id)!);
    corner = (cell, node) => sums.get(mesh.labels[cell] * count + node)!;
    values = sums.values();
  }
  let low = Infinity,
    high = -Infinity;
  for (const value of values) {
    low = Math.min(low, value);
    high = Math.max(high, value);
  }
  return { ...field, corner, limits: [low, high] };
}
export function interpolate(mesh: Mesh, values: number[], pt: Vec, corner?: CornerValue) {
  const hit = locate(mesh, pt);
  if (hit && corner?.evaluate) return corner.evaluate(hit.cell, hit.weights);
  return hit ? hit.nodes.reduce((v, j, k) => v + hit.weights[k] * (corner ? corner(hit.cell, j) : values[j]), 0) : NaN;
}

// Cut tetrahedra directly, retaining each section polygon for the wire view.
// For a coincident face only the tetrahedron on the retained side owns it.
export function section(
  mesh: Mesh,
  values: number[],
  axis: number,
  plane: number,
  first: boolean,
  shell: number[][] = [],
  corner?: CornerValue,
) {
  const vertices: Vec[] = [],
    intensity: number[] = [],
    triangles: Vec[] = [],
    wire: Vec[] = [];
  const u = (axis + 1) % 3,
    v = (axis + 2) % 3;
  const owners: number[] = [];
  const coordinates: number[][] = [];
  const { points, cells } = mesh;
  const distances = points.map((pt) => (pt[axis] - plane) * (first ? -1 : 1));
  const tolerance = distances.reduce((m, d) => Math.max(m, Math.abs(d)), 0) * 1e-12;
  const signed = distances.map((d) => (Math.abs(d) < tolerance ? 0 : d));
  for (const group of [cells, shell]) {
    for (const [owner, nodes] of group.entries()) {
      if (!(group === cells ? nodes : nodes.slice(0, 3)).some((i) => signed[i] < 0)) continue;
      const cap = group === cells;
      const cell = cap ? owner : nodes[4];
      const width = cap ? 4 : 3;
      if (cap && !nodes.some((i) => signed[i] >= 0)) continue;
      const ring: number[] = [];
      for (let k = 0; k < width; k++) {
        const a = nodes[k];
        if (signed[a] === 0 || (!cap && signed[a] < 0)) {
          ring.push(vertices.push(points[a]) - 1);
          if (corner?.evaluate) coordinates.push(nodes.map((_, j) => +(j === k)));
          if (values.length) intensity.push(corner ? corner(cell, a) : values[a]);
        }
        for (let l = k + 1; l <= (cap ? width - 1 : k + 1); l++) {
          const b = nodes[l % width];
          if (signed[a] * signed[b] >= 0) continue;
          const t = signed[a] / (signed[a] - signed[b]);
          ring.push(vertices.push(points[a].map((x, j) => x + t * (points[b][j] - x)) as Vec) - 1);
          if (corner?.evaluate) {
            const weights = nodes.map((_, j) => (j === k ? 1 - t : j === l ? t : 0));
            coordinates.push(weights);
            intensity.push(corner.evaluate(cell, weights));
          } else if (values.length) {
            const left = corner ? corner(cell, a) : values[a],
              right = corner ? corner(cell, b) : values[b];
            intensity.push(left + t * (right - left));
          }
        }
      }
      if (ring.length < 3) continue;
      if (cap) {
        const x = ring.reduce((s, j) => s + vertices[j][u], 0) / ring.length;
        const y = ring.reduce((s, j) => s + vertices[j][v], 0) / ring.length;
        const angle = (j: number) => Math.atan2(vertices[j][v] - y, vertices[j][u] - x);
        ring.sort((a, b) => angle(a) - angle(b));
        wire.push(...ring.map((i) => vertices[i]), vertices[ring[0]], [NaN, NaN, NaN]);
      }
      for (let k = 2; k < ring.length; k++) {
        const tri: Vec = [ring[0], ring[k - 1], ring[k]];
        if (corner?.evaluate && cap) {
          // Sample the quadratic trace at each cut edge midpoint. The wire
          // overlay continues to show the true tetrahedron intersections.
          const middle = tri.map((a, j) => {
            const b = tri[(j + 1) % 3];
            const weights = coordinates[a].map((w, d) => (w + coordinates[b][d]) / 2);
            coordinates.push(weights);
            intensity.push(corner.evaluate!(cell, weights));
            return vertices.push(vertices[a].map((v, d) => (v + vertices[b][d]) / 2) as Vec) - 1;
          }) as Vec;
          for (let j = 0; j < 3; j++) triangles.push([tri[j], middle[j], middle[(j + 2) % 3]]);
          triangles.push(middle);
          owners.push(cell, cell, cell, cell);
        } else {
          triangles.push(tri);
          owners.push(cell ?? owner);
        }
      }
    }
  }
  return { vertices, intensity, triangles, wire, owners };
}

// Negative regions are hidden. Keep one face per interface, preferring the solid over background.
export function meshFaces({ points, cells }: Mesh, region: (cell: number) => number) {
  const faces = new Map<number, number[]>();
  const n = points.length;
  for (let c = 0; c < cells.length; c++) {
    const tet = cells[c],
      label = region(c);
    if (label < 0) continue;
    for (let d = 0; d < 4; d++) {
      const a = tet[(d + 1) % 4],
        b = tet[(d + 2) % 4],
        e = tet[(d + 3) % 4];
      const min = Math.min(a, b, e),
        max = Math.max(a, b, e);
      const key = (min * n + a + b + e - min - max) * n + max;
      const prev = faces.get(key);
      if (!prev) {
        const [x, y, z] = points[a];
        const [ux, uy, uz] = points[b].map((val, k) => val - points[a][k]);
        const [vx, vy, vz] = points[e].map((val, k) => val - points[a][k]);
        const opposite = points[tet[d]];
        const inward =
          (uy * vz - uz * vy) * (opposite[0] - x) +
            (uz * vx - ux * vz) * (opposite[1] - y) +
            (ux * vy - uy * vx) * (opposite[2] - z) >
          0;
        faces.set(key, inward ? [a, e, b, label, c] : [a, b, e, label, c]);
      } else if (prev[3] === label) faces.delete(key);
      else if (!prev[3]) faces.set(key, [prev[0], prev[2], prev[1], label, c]);
    }
  }

  return Array.from(faces.values());
}
export function meshEdges(points: Vec[], faces: number[][]) {
  const wire: Vec[] = [],
    seen = new Set<number>();
  const gap: Vec = [NaN, NaN, NaN];
  for (const face of faces)
    for (let k = 0; k < 3; k++) {
      const a = face[k],
        b = face[(k + 1) % 3],
        key = Math.min(a, b) * points.length + Math.max(a, b);
      if (seen.has(key)) continue;
      seen.add(key);
      wire.push(points[a], points[b], gap);
    }
  return wire;
}
