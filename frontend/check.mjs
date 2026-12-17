import { build } from "esbuild";
import assert from "node:assert/strict";
const built = await build({
  stdin: {
    contents:
      'export * from "./src/project3"; export * from "./src/parameters"; export * from "./src/model"; export * from "./src/catalog"; export * from "./src/previews"; export * from "./src/solid"; export * from "./src/surfaces"; export {displayField,section, meshFaces, meshEdges} from "./src/tetra"',
    resolveDir: process.cwd(),
  },
  bundle: true,
  format: "esm",
  write: false,
});
const {
  expressions,
  prepare,
  scatteringCheck,
  wavelengthGrid,
  assign,
  validate,
  displayField,
  rescaleGrid,
  meshSeries,
  convergenceRows,
  meshCandidates,
  meshLimit,
  difference,
  exterior,
  indexAt,
  resolve,
  project,
  parse,
  catalog,
  captions,
  previews,
  examples,
  preset,
  parseVolume,
  extrude,
  interpolate,
  section: cutSection,
  meshFaces,
  meshEdges,
  curvedSurface,
  roundLayers,
} = await import("data:text/javascript;base64," + Buffer.from(built.outputFiles[0].contents).toString("base64"));
const expr = expressions("width = 500 nm\ngap = 0.15 µm\npitch = width + gap");
assert.equal(expr.length("-pitch/2"), -0.325);
assert.throws(() => expr.length("width + 1"));
assert.throws(() => expr.length("window.alert(1)"));
assert.throws(() => expr.length("width / 0"));
assert.throws(() => indexAt("silicon", 500));
assert(Math.abs(indexAt("silica", 1550) - 1.444023621703261) < 1e-12);
assert(indexAt("silica", 1310) > indexAt("silica", 1550));
assert.equal(new Set(catalog.map(([name]) => name)).size, catalog.length);
for (const [name] of catalog) {
  assert.match(previews[name], /^data:image[/]webp;base64,/);
  assert.ok(captions[name]);
  if (name === "EME cavity") continue;
  const model = project(name);
  assert.equal(model.name, name);
  assert.ok(model.items.length > 0 && model.items.length <= 24);
  for (const shape of model.items) {
    assert.ok(2 * Math.abs(shape.x) + shape.w <= model.w + 1e-10, name);
    assert.ok(2 * Math.abs(shape.y) + shape.h <= model.h + 1e-10, name);
  }
  assert.deepEqual(parse(JSON.parse(JSON.stringify(model))), model);
}
const drawing = project("Directional coupler");
drawing.bg.model = "silica";
drawing.parameters = "gap = 100 nm";
drawing.items[0].bind = { x: "-(gap + 500 nm) / 2" };
assert.equal(resolve(drawing).items[0].x, -0.3);
drawing.study.wavelength = 1310;
drawing.parameters = "gap = 200 nm";
assert.equal(resolve(drawing).items[0].x, -0.35);
assert.equal(drawing.bg.n, indexAt("silica", 1310));
assert.deepEqual(parse(JSON.parse(JSON.stringify(drawing))), drawing);

assert.equal(new Set([...examples, ...catalog.map(([name]) => name)]).size, examples.length + catalog.length);
for (const name of examples) {
  assert.match(previews[name], /^data:image[/]webp;base64,/);
  assert.ok(captions[name]);
  const volume = preset(name);
  assert.deepEqual(parseVolume(JSON.parse(JSON.stringify(volume))), volume);
  assert.equal(volume.name, name);
  assert.ok(volume.grid.reduce((a, b) => a * b, 1) <= (volume.physics === "wave" ? 2000 : 12000));
}
const section = project("Directional coupler");
const solid = extrude(section);
assert.equal(solid.physics, "wave");
assert.equal(solid.wavelength, 1.55);
assert.equal(solid.items[0].center[0], section.items[0].x);
assert.equal(solid.items[0].size[2], solid.size[2] / 2);
assert.throws(() => extrude(project("Biaxial guide")));
assert.throws(() => parseVolume({ ...solid, grid: [1] }));

const sphere = preset("Dielectric sphere");
const { vertices, triangles } = curvedSurface(sphere.items[0]);
assert.equal(triangles.length, 2 * vertices.length - 4);
for (const point of vertices) assert.ok(Math.abs(Math.hypot(...point) - 0.8) < 1e-12);
const incidences = new Map();
for (const tri of triangles)
  for (let k = 0; k < 3; k++) {
    const key = [tri[k], tri[(k + 1) % 3]].sort((a, b) => a - b).join(",");
    incidences.set(key, (incidences.get(key) ?? 0) + 1);
  }
assert.ok([...incidences.values()].every((n) => n === 2));
assert.equal(roundLayers(sphere).length, 1);
assert.equal(roundLayers(preset("Perforated bridge")).length, 0);
const points = Array.from({ length: 8 }, (_, i) => sphere.size.map((s, k) => s * (((i >> k) & 1) - 0.5)));
points.push([0.13, -0.41, 0.22]);
const cells = [];
for (const [a, b, c, d] of [
  [0, 1, 3, 2],
  [4, 5, 7, 6],
  [0, 2, 6, 4],
  [1, 3, 7, 5],
  [0, 1, 5, 4],
  [2, 3, 7, 6],
])
  cells.push([a, b, c, 8], [a, c, d, 8]);
const mesh = { points, cells };
const outer = meshFaces(mesh, () => 1);
assert.equal(outer.length, 12);
assert.equal(meshEdges(points, outer).length, 18 * 3);
assert.ok(outer.every((f) => !f.slice(0, 3).includes(8) && f.slice(0, 3).every((n) => cells[f[4]].includes(n))));
assert.equal(meshFaces(mesh, (c) => (c === 2 ? 1 : -1)).length, 4);
const interfaces = meshFaces(mesh, (c) => (c === 2 ? 1 : 0));
assert.equal(interfaces.filter((f) => f[3] === 1 && f[4] === 2).length, 4);
assert.equal(interfaces.length, 15);
const samples = points.map(([x, y, z]) => 2 * x - 3 * y + 4 * z + 7);
for (const pt of [...vertices, [2, 1.5, 1], [-2, -1.5, -1]])
  assert.ok(Math.abs(interpolate(mesh, samples, pt) - (2 * pt[0] - 3 * pt[1] + 4 * pt[2] + 7)) < 1e-11);

for (const plane of [-1, -0.41, 0, 0.22, 0.61, 1]) {
  const cut = cutSection(mesh, samples, 2, plane, plane === -1);
  let area = 0;
  for (const triangle of cut.triangles) {
    const [a, b, c] = triangle.map((i) => cut.vertices[i]);
    area += Math.abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2;
  }
  assert.ok(Math.abs(area - 12) < 1e-10);
  cut.vertices.forEach(([x, y, z], i) => {
    assert.ok(Math.abs(z - plane) < 1e-11);
    assert.ok(Math.abs(cut.intensity[i] - (2 * x - 3 * y + 4 * z + 7)) < 1e-11);
  });
}
assert.ok(Number.isNaN(interpolate(mesh, samples, [2.1, 0, 0])));

const shared = prepare(preset("Buried heat source"));
const previousHeat = shared.items[1].mat.q;
assign(shared, 1, shared.items[0].medium);
shared.media.find((m) => m.id === shared.items[0].medium).mat.k = 17;
const linked = prepare(shared);
assert.equal(linked.items[1].mat.k, 17);
assert.equal(linked.items[1].mat.q, previousHeat);
assert.equal(linked.items[0].mat.q, 0);
assert.deepEqual(parseVolume(JSON.parse(JSON.stringify(linked))), linked);
assert.deepEqual(validate(linked), []);
assert.equal(validate({ ...linked, grid: [48, 48, 48] })[0].mode, "Mesh");
assert.throws(() => parseVolume({ ...linked, contacts: { sink: { meshId: "x", faces: [[0, 1, -1]] } } }));
const local = structuredClone(linked);
assign(local, 1, "");
local.media.find((m) => m.id === local.items[1].medium).mat.k = 8;
const detached = prepare(parseVolume(JSON.parse(JSON.stringify(local))));
assert.equal(detached.items[1].mat.k, 8);
assert.equal(detached.items[0].mat.k, 17);
assert.equal(detached.items[1].mat.q, previousHeat);
assign(detached, 1, linked.items[0].medium);
assert.deepEqual(prepare(detached), linked);
const dense = { ...local, physics: "wave", grid: [6, 6, 20], pml: 4 };
dense.items[0].meshSize = 0.1;
const candidates = [...meshCandidates(dense)];
assert.deepEqual(candidates[0].grid, dense.grid);
assert.ok(candidates[0].items[0].meshSize > 0.1);
assert.equal(dense.items[0].meshSize, 0.1);
assert.ok(
  candidates.every((p) => p.grid[2] === 20 && p.pml === 4 && p.wavelength === dense.wavelength && validate(p).length === 0),
);
assert.ok(meshLimit("Reduce mesh intervals or increase local spacing to stay within 16,000 tetrahedra."));
assert.ok(!meshLimit("Ports need a lossless background."));
const regionMesh = { ...mesh, labels: cells.map(() => 1) };
assert.equal(exterior(regionMesh, 1).length, 12);
const base = { project: sphere, data: { ...mesh, fields: [{ name: "Potential", unit: "V", values: samples }] } };
const shifted = { name: "Potential", unit: "V", values: samples.map((n) => n + 2) };
assert.ok(difference(base, base, shifted).values.every((v) => Math.abs(v - 2) < 1e-10));
assert.equal(difference(base, base, { ...shifted, unit: "K" }), undefined);

// Two materials sharing a face have distinct one-sided current densities.
const interfaceMesh = {
  points: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
    [0, 0, -1],
  ],
  cells: [
    [0, 1, 2, 3],
    [0, 1, 2, 4],
  ],
  labels: [1, 0],
  volumes: [1, 3],
};
const current = { name: "Current density", unit: "A/m²", values: [8, 8, 8, 2, 10], cellValues: [2, 10] };
const separated = displayField(interfaceMesh, current, "material");
assert.deepEqual(separated.limits, [2, 10]);
assert.equal(separated.corner(0, 0), 2);
assert.equal(separated.corner(1, 0), 10);
const mixed = displayField({ ...interfaceMesh, labels: [1, 1] }, current, "material");
assert.equal(mixed.corner(0, 0), 8);
const raw = displayField(interfaceMesh, current, "raw");
assert.equal(raw.corner(0, 0), 2);
assert.equal(displayField(interfaceMesh, current, "nodal").corner, undefined);
for (const field of [separated, raw]) {
  const cut = cutSection(interfaceMesh, field.values, 0, 0.2, false, [], field.corner);
  assert.deepEqual(cut.owners, [0, 1]);
  cut.triangles.forEach((tri, i) => tri.forEach((n) => assert.equal(cut.intensity[n], current.cellValues[i])));
  assert.equal(interpolate(interfaceMesh, field.values, [0.25, 0.25, -0.25], field.corner), 10);
  const clipped = cutSection(
    interfaceMesh,
    field.values,
    0,
    0.2,
    false,
    meshFaces(interfaceMesh, () => 1),
    field.corner,
  );
  clipped.triangles.forEach((tri, i) =>
    tri.forEach((n) => assert.equal(clipped.intensity[n], current.cellValues[clipped.owners[i]])),
  );
}
const model = prepare(preset("Perforated bridge"));
model.items[1].meshSize = 0.15;
const coarse = structuredClone(model);
rescaleGrid(coarse, [8, 6, 5]);
assert.equal(coarse.items[1].meshSize, 0.3);
const trial = { id: 1, project: coarse, data: { meshId: "a", cells: [0, 1], metrics: [["Power", 0]], fields: [current] } };
const refined = {
  id: 2,
  project: model,
  data: { meshId: "b", cells: [0, 1, 2], metrics: [["Power", 1]], fields: [{ ...current, cellValues: [3, 11, 4] }] },
};
const series = meshSeries(
  [refined, trial, { ...trial, project: { ...model, voltage: 8 }, data: { ...trial.data, meshId: "c" } }],
  refined,
);
assert.deepEqual(series, [trial, refined]);
assert.equal(convergenceRows(series, "Peak |Current density| (A/m²)")[1].percent, 10);
assert.equal(convergenceRows(series, "Power")[1].percent, undefined);
assert.equal(convergenceRows(series, "Power")[1].change, 1);

const particle = preset("Broadside cylinder");
assert.equal(particle.physics, "scattering");
assert.equal(preset("Scattering post").physics, "wave");
assert.deepEqual(validate(prepare(particle)), []);
assert.throws(() => parseVolume({ ...particle, angles: [1, 2] }));
assert.throws(() => parseVolume({ ...particle, shell: 0 }));
assert.deepEqual(validate({ ...particle, grid: [24, 24, 24], shell: 6 }), []);
assert.throws(() => parseVolume({ ...particle, ramPercent: 81 }));
assert.throws(() => parseVolume({ ...particle, maxMinutes: -1 }));
assert.ok(meshLimit("RAM estimate 1,122 MiB exceeds the 454 MiB budget."));
assert.ok(meshLimit("Mesh preview needs at least 40,000 tetrahedra including PML."));
assert.ok(meshLimit("Estimated solve 123 s exceeds the 1 min budget."));
assert.ok(validate({ ...particle, bg: { ...particle.bg, loss: 0.1 } }).some((issue) => issue.mode === "Materials"));
assert.deepEqual(wavelengthGrid(particle, 8), [10, 10, 10]);
assert.deepEqual(prepare({ ...particle, wavelength: 0.5 }).grid, [16, 16, 16]);
assert.throws(() => parseVolume({ ...particle, linearSolver: "other" }));
const recoveredMesh = {
  points: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ],
  cells: [[0, 1, 2, 3]],
  sampleIds: Array.from({ length: 10 }, (_, i) => i),
};
const quadratic = displayField(
  recoveredMesh,
  { values: [0, 1, 0, 0], cellValues: [0.0625], quadratic: [0, 1, 0, 0, 0.25, 0, 0, 0.25, 0.25, 0] },
  "quadratic",
);
const trace = cutSection(recoveredMesh, quadratic.values, 2, 0.2, false, [], quadratic.corner);
assert.equal(trace.triangles.length, 4);
assert.equal(trace.owners.length, 4);
trace.vertices.forEach(([x], i) => assert.ok(Math.abs(trace.intensity[i] - x * x) < 1e-12));
assert.ok(Math.abs(interpolate(recoveredMesh, quadratic.values, [0.3, 0.1, 0.2], quadratic.corner) - 0.09) < 1e-12);
const checks = [1, 1.02, 1.03].map((v, i) => ({
  data: {
    cells: Array(i + 1),
    metrics: [
      ["Scattering", v],
      ["Absorption", 0],
      ["Extinction", v],
      ["Mismatch", 1],
    ],
  },
}));
assert.equal(scatteringCheck(checks.slice(1)), undefined);
assert.equal(scatteringCheck(checks).stable, true);
checks[2].data.metrics[3][1] = 5;
assert.equal(scatteringCheck(checks).stable, false);
