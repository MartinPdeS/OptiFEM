import { locate, section, meshFaces, meshEdges, DisplayField } from "./tetra";
import { palettes, Palette } from "./analysis";
import { color } from "./model";
import { Vec, Volume, VolumeResult } from "./solid";

import { curvedSurface, interpolate, roundLayers } from "./surfaces";
export const views = ["Solids", "Mesh", "Surface", "Slice", "Clip", "Isosurface", "Volume", "Streamlines"];
const axes = ["x", "y", "z"];
const components = (pts: Vec[]) => ({ x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), z: pts.map((p) => p[2]) });
export function volumeFigure(
  p: Volume,
  r: VolumeResult,
  view: string,
  field: DisplayField | undefined,
  axis: number,
  position: number,
  level: number,
  light: boolean,
  selected: number,
  compact: boolean,
  options: {
    grid: boolean;
    frame: boolean;
    palette: string;
    camera: string;
    paths: boolean;
    local: boolean;
    revision: number;
    quality: string;
    meshView?: string;
    range?: number[];
    log: boolean;
    overlay: boolean;
    cross: boolean;
    arrows: number;
  },
  probes: Vec[],
) {
  const data: object[] = [];
  const ink = light ? "#354563" : "#b9c9de";
  const line = light ? "#becbdc" : "#344355";
  const round = view === "Surface" && field?.corner ? [] : roundLayers(p);
  const surfaceView = view === "Surface";
  const size = Math.max(...p.size);
  const fit = (compact ? 1.02 : 1.55) / size;
  const face = axes.indexOf(options.camera);
  const eye =
    face < 0 ? { x: 1.42, y: -1.6, z: 1.1 } : { x: face === 0 ? 2.4 : 0, y: face === 1 ? -2.4 : 0, z: face === 2 ? 2.4 : 0 };
  const scene: Record<string, unknown> = {
    aspectmode: "manual",
    aspectratio: { x: p.size[0] * fit, y: p.size[1] * fit, z: p.size[2] * fit },
    camera: { eye, up: face === 2 ? { x: 0, y: 1, z: 0 } : { x: 0, y: 0, z: 1 }, projection: { type: "orthographic" } },
    dragmode: "orbit",
    uirevision: String(options.revision),
  };
  axes.forEach(
    (key, i) =>
      (scene[key + "axis"] = {
        title: { text: key + " (µm)" },
        range: [-p.size[i] / 2, p.size[i] / 2],
        visible: options.grid && face !== i,
        gridcolor: line,
        zeroline: false,
        showspikes: false,
        zerolinecolor: line,
        showbackground: false,
        nticks: 5,
      }),
  );
  const layout = {
    scene,
    margin: { t: 8, l: 0, r: 0, b: 0 },
    paper_bgcolor: "transparent",
    font: { size: 11, color: ink },
    showlegend: false,
  };
  const corners = Array.from({ length: 8 }, (_, i) => p.size.map((s, k) => s * (((i >> k) & 1) - 0.5)) as Vec);
  const edges: Vec[] = [];
  for (let i = 0; i < 8; i++)
    for (let d = 0; d < 3; d++) if (!(i & (1 << d))) edges.push(corners[i], corners[i | (1 << d)], [NaN, NaN, NaN]);
  if (options.frame)
    data.push({
      type: "scatter3d",
      mode: "lines",
      ...components(edges),
      line: { color: ink, width: 1.5 },
      opacity: 0.32,
      hoverinfo: "skip",
    });
  const { points, cells, labels } = r;
  const geometry = view === "Solids" || view === "Mesh" || !field;
  const values = field?.values ?? [];
  const [low, high] = field?.limits ?? [0, 1];
  const signed = low < 0 && high > 0;
  const limit = Math.max(Math.abs(low), Math.abs(high));
  const lut = palettes[options.palette as Palette];
  const bottom = options.range?.[0] ?? (signed ? -limit : low),
    top = options.range?.[1] ?? (signed ? limit : high);
  const scale = {
    colorscale: signed
      ? "RdBu"
      : lut.map((hex, i, a) => {
          const t = i / (a.length - 1);
          return [
            options.log && bottom > 0 && top > bottom && i > 0 && i < a.length - 1
              ? (bottom * (top / bottom) ** t - bottom) / (top - bottom)
              : t,
            hex,
          ];
        }),
    reversescale: signed,
    cmin: bottom,
    cmax: top,
    colorbar: { title: { text: field?.unit }, len: 0.62, thickness: 10, outlinewidth: 0, tickformat: ".3~g", x: 0.95 },
    showscale: true,
  };
  const grid = p.grid;
  const plane = p.size[axis] * (position - 0.5);
  const threshold = low + (high - low) * level;
  const layers = p.items.filter((s) => s.op === "layer");
  const smooth = new Set(round.map((s) => layers.indexOf(s) + 1));
  if (view === "Solids" || surfaceView || view === "Streamlines") {
    round.forEach((s, i) => {
      const { vertices, triangles, rimCount } = curvedSurface(s);
      const intensity = surfaceView ? vertices.map((pt) => interpolate(r, values, pt)) : [];
      const min = Math.min(...intensity),
        max = Math.max(...intensity);
      const symmetric = Math.max(Math.abs(min), Math.abs(max));
      const local =
        !options.range && !options.log && options.local && layers.length === 1 && max - min > 1e-10 * Math.max(1e-30, symmetric);
      const tint = p.items[selected] === s ? "#ffb35f" : color(layers.indexOf(s) * 2);
      const rgb = [1, 3, 5].map((i) => parseInt(tint.slice(i, i + 2), 16));
      // Shade only the design preview. Keep scalar colors independent of illumination.
      const paint = surfaceView
        ? {
            ...scale,
            intensity,
            showscale: i === 0,
            ...(local ? { cmin: signed ? -symmetric : min, cmax: signed ? symmetric : max } : {}),
          }
        : {
            vertexcolor: vertices.map((pt, j) => {
              const normal = pt.map((v, k) => ((v - s.center[k]) * 2) / s.size[k]);
              if (s.kind === "cylinder") {
                if (j < rimCount) normal[2] = 0;
                else normal[0] = normal[1] = 0;
              }
              const [x, y, z] = normal;
              const key = Math.max(0, -0.17 * x - 0.74 * y + 0.65 * z);
              const fill = Math.max(0, 0.8 * x + 0.56 * y + 0.19 * z);
              const specular = Math.pow(Math.max(0, 0.16 * x - 0.843 * y + 0.51 * z), 28);
              const gain = 0.29 + 0.75 * key + 0.4 * fill;
              return (
                "rgb(" +
                rgb
                  .map((v, k) =>
                    Math.min(255, Math.round(v * gain + specular * 75 + key ** 4 * 30 + fill ** 4 * [12, 45, 68][k])),
                  )
                  .join(",") +
                ")"
              );
            }),
            opacity: view === "Streamlines" ? 0.18 : 1,
          };
      data.push({
        type: "mesh3d",
        ...components(vertices),
        i: triangles.map((t) => t[0]),
        j: triangles.map((t) => t[1]),
        k: triangles.map((t) => t[2]),
        ...paint,
        flatshading: false,
        name: s.name,
        meta: p.items.indexOf(s),
        lighting: { ambient: 1, diffuse: 0, specular: 0, fresnel: 0 },
        hovertemplate:
          "x %{x:.4g} · y %{y:.4g} · z %{z:.4g} µm" +
          (surfaceView ? "<br>%{intensity:.5g} " + field?.unit : "") +
          "<extra>%{fullData.name}</extra>",
      });
    });
  }
  const shell: number[][] = [];
  const whole = view === "Mesh" && options.meshView !== "Section";
  const elements = options.quality === "wire";
  const faces = whole
    ? meshFaces(r, (c) => {
        if (options.meshView === "Solids" && !labels[c]) return -1;
        if (options.quality === "poor") return r.ratios[c] < 0.1 ? 1 : -1;
        return elements ? labels[c] : 1;
      })
    : [];
  if ((geometry && elements) || surfaceView || view === "Clip") {
    const surface = whole
      ? faces.filter((f) => f[3] !== 0)
      : meshFaces(r, (c) => {
          const label = geometry || surfaceView ? labels[c] : 1;
          return !label || ((view === "Solids" || surfaceView) && smooth.has(label)) ? -1 : label;
        });
    const style = geometry
      ? {
          facecolor: surface.map((f) => (layers[f[3] - 1] === p.items[selected] ? "#f6b95e" : color((f[3] - 1) * 2))),
          flatshading: true,
          opacity: view === "Mesh" && !whole ? 0.3 : 1,
        }
      : { ...scale, showscale: !surfaceView || !round.length, intensity: values };
    if (view === "Clip") for (const f of surface) shell.push(f);
    else if (surfaceView && field?.corner && surface.length) {
      // Duplicate face vertices so adjacent elements can retain different values.
      const indices = surface.flatMap((f) => f.slice(0, 3));
      const corner = field.corner;
      data.push({
        type: "mesh3d",
        ...components(indices.map((i) => points[i])),
        i: surface.map((_, i) => 3 * i),
        j: surface.map((_, i) => 3 * i + 1),
        k: surface.map((_, i) => 3 * i + 2),
        intensity: indices.map((node, i) => corner(surface[Math.floor(i / 3)][4], node)),
        ...scale,
        lighting: { ambient: 1, diffuse: 0, specular: 0 },
        hovertemplate: "%{intensity:.5g} " + field.unit + "<extra></extra>",
      });
    } else if (surface.length)
      data.push({
        type: "mesh3d",
        ...components(points),
        i: surface.map((f) => f[0]),
        j: surface.map((f) => f[1]),
        k: surface.map((f) => f[2]),
        ...style,
        lighting: geometry
          ? { ambient: 0.75, diffuse: 0.38, specular: 0.03, facenormalsepsilon: 1e-14 }
          : { ambient: 1, diffuse: 0, specular: 0 },
        hovertemplate: "x %{x:.4g} · y %{y:.4g} · z %{z:.4g} µm<extra></extra>",
      });
  }
  if (view === "Mesh" || view === "Clip" || view === "Slice") {
    const { triangles, vertices, intensity, wire, owners } = whole
      ? {
          triangles: faces,
          vertices: points,
          intensity: [],
          owners: faces.map((f) => f[4]),
          wire: meshEdges(points, elements ? faces.filter((f) => f[3] !== 0) : faces),
        }
      : section(r, values, axis, plane, position === 0, shell, field?.corner);
    if (view === "Mesh") {
      if (whole && elements && options.meshView !== "Solids") {
        const domain = faces.filter((f) => !f[3]);
        if (domain.length)
          data.push({
            type: "scatter3d",
            mode: "lines",
            line: { width: 1.2, color: ink },
            opacity: domain.length === faces.length ? 0.65 : 0.19,
            ...components(meshEdges(points, domain)),
            hoverinfo: "skip",
          });
      }
      if (!elements) {
        const size = options.quality === "size",
          poor = options.quality === "poor";
        const metrics = size ? r.volumes.map((v) => Math.cbrt(v)) : r.ratios;
        const shown = triangles.filter((_, i) => !poor || metrics[owners[i]] < 0.1);
        if (shown.length)
          data.push({
            type: "mesh3d",
            ...components(vertices),
            i: shown.map((f) => f[0]),
            j: shown.map((f) => f[1]),
            k: shown.map((f) => f[2]),
            intensity: owners.map((i) => metrics[i]).filter((v) => !poor || v < 0.1),
            intensitymode: "cell",
            colorscale: size
              ? "Viridis"
              : [
                  [0, "#c32f4a"],
                  [0.1, "#e87f4c"],
                  [0.3, "#f6c875"],
                  [0.7, "#47c7b1"],
                  [1, "#2080b0"],
                ],
            cmin: 0,
            cmax: size ? Math.max(...metrics) : 1,
            colorbar: { title: { text: size ? "∛V · µm" : "Quality" }, thickness: 10, len: 0.63 },
            lighting: { ambient: 1, diffuse: 0, specular: 0 },
          });
      }
      if (wire.length)
        data.push({
          type: "scatter3d",
          mode: "lines",
          line: { width: whole ? 2.4 : 1.3, color: whole ? "#102339" : ink },
          opacity: whole ? 1 : elements ? 0.72 : 0.35,
          ...components(wire),
          hoverinfo: "skip",
        });
    } else {
      if (options.arrows && field?.vectors && view === "Slice") {
        // Sample actual section triangles in uniform screen-independent bins.
        // Arrow length is constant to make small vector directions legible.
        const arrows: Vec[] = [],
          seen = new Set<string>();
        const u = (axis + 1) % 3,
          v = (axis + 2) % 3,
          length = (Math.min(p.size[u], p.size[v]) * 0.65) / options.arrows;
        const peak = Math.max(...field.values);
        const gap: Vec = [NaN, NaN, NaN];
        triangles.forEach((tri, i) => {
          const vector = field.vectors![owners[i]],
            norm = Math.hypot(...vector);
          if (norm <= peak * 1e-10) return;
          const center = [0, 1, 2].map((k) => tri.reduce((a, j) => a + vertices[j][k] / 3, 0)) as Vec;
          const key = [u, v].map((k) => Math.floor((center[k] / p.size[k] + 0.5) * options.arrows)).join();
          if (seen.has(key)) return;
          seen.add(key);
          const dir = vector.map((x) => x / norm);
          const side: Vec = Math.abs(dir[2]) < 0.9 ? [-dir[1], dir[0], 0] : [0, -dir[2], dir[1]];
          const wing = 0.16 / Math.hypot(...side);
          const tip = center.map((x, k) => x + dir[k] * length) as Vec;
          arrows.push(
            center,
            tip,
            gap,
            ...[-1, 1].flatMap((sign) => [
              tip,
              tip.map((x, k) => x + length * (-0.31 * dir[k] + sign * wing * side[k])) as Vec,
              gap,
            ]),
          );
        });
        if (arrows.length)
          data.push({
            type: "scatter3d",
            mode: "lines",
            ...components(arrows),
            line: { color: "#f6fbff", width: 3 },
            hoverinfo: "skip",
          });
      }
      if (view === "Slice" && layers.length > smooth.size) {
        // Section triangles duplicate their vertices. Match endpoints in
        // physical coordinates to keep only interfaces between regions.
        const edges = new Map<string, number>(),
          outline: Vec[] = [];
        const keys = vertices.map((pt) => pt.map((v, k) => Math.round((v / p.size[k]) * 1e10)).join(","));
        triangles.forEach((tri, i) => {
          const label = r.labels[owners[i]];
          tri.forEach((a, j) => {
            const b = tri[(j + 1) % 3],
              key = [keys[a], keys[b]].sort().join("/");
            const previous = edges.get(key);
            if (previous === undefined) edges.set(key, label);
            else if (previous !== label && !smooth.has(label) && !smooth.has(previous))
              outline.push(vertices[a], vertices[b], [NaN, NaN, NaN]);
          });
        });
        if (outline.length)
          data.push({
            type: "scatter3d",
            mode: "lines",
            ...components(outline),
            line: { color: "#fff", width: 3 },
            hoverinfo: "skip",
          });
      }
      if (options.overlay)
        data.push({
          type: "scatter3d",
          mode: "lines",
          line: { width: 1, color: ink },
          opacity: 0.55,
          ...components(wire),
          hoverinfo: "skip",
        });
      if (view === "Slice" && options.cross)
        for (const d of [0, 1, 2].filter((k) => k !== axis)) {
          const cut = section(r, values, d, 0, false, [], field?.corner);
          data.push({
            type: "mesh3d",
            ...components(cut.vertices),
            i: cut.triangles.map((t) => t[0]),
            j: cut.triangles.map((t) => t[1]),
            k: cut.triangles.map((t) => t[2]),
            intensity: cut.intensity,
            ...scale,
            showscale: false,
            lighting: { ambient: 1, diffuse: 0, specular: 0 },
          });
        }
      data.push({
        type: "mesh3d",
        ...components(vertices),
        i: triangles.map((t) => t[0]),
        j: triangles.map((t) => t[1]),
        k: triangles.map((t) => t[2]),
        intensity,
        ...scale,
        lighting: { ambient: 1, diffuse: 0, specular: 0 },
        hovertemplate: "%{intensity:.5g} " + field?.unit + "<extra></extra>",
      });
    }
  }
  if (view === "Slice") {
    const u = (axis + 1) % 3,
      v = (axis + 2) % 3;
    for (const s of round) {
      const offset = plane - s.center[axis],
        radius = s.size[0] / 2;
      if (Math.abs(offset) >= s.size[axis] / 2) continue;
      const circle = s.kind === "cylinder" && axis === 2 ? radius : Math.sqrt(radius * radius - offset * offset);
      const outline =
        s.kind === "cylinder" && axis !== 2
          ? [
              [-1, -1],
              [1, -1],
              [1, 1],
              [-1, 1],
              [-1, -1],
            ].map(([side, end]) => {
              const pt = [...s.center] as Vec;
              pt[axis] = plane;
              pt[1 - axis] += circle * side;
              pt[2] += (s.size[2] * end) / 2;
              return pt;
            })
          : Array.from({ length: 129 }, (_, i) => {
              const pt = [...s.center] as Vec;
              pt[axis] = plane;
              pt[u] += circle * Math.cos((i * Math.PI) / 64);
              pt[v] += circle * Math.sin((i * Math.PI) / 64);
              return pt;
            });
      data.push({
        type: "scatter3d",
        mode: "lines",
        ...components(outline),
        line: { color: "#ffffff", width: 3 },
        name: s.name,
        hoverinfo: "name",
      });
    }
  } else if (view === "Volume" || view === "Isosurface") {
    const iso = view === "Isosurface";
    // Plotly volume traces require a regular lattice. Resample only for rendering.
    const lattice: Vec[] = [];
    const steps = grid.map((n) => Math.max(28, n));
    for (let i = 0; i <= steps[0]; i++)
      for (let j = 0; j <= steps[1]; j++)
        for (let k = 0; k <= steps[2]; k++) lattice.push([i, j, k].map((t, d) => p.size[d] * (t / steps[d] - 0.5)) as Vec);

    data.push({
      type: iso ? "isosurface" : "volume",
      ...components(lattice),
      value: lattice.map((pt) => interpolate(r, values, pt)),
      ...scale,
      isomin: threshold,
      isomax: iso ? threshold : high,
      opacity: iso ? 0.84 : 0.12,
      surface: { count: iso ? 1 : 14 },
      caps: { x: { show: false }, y: { show: false }, z: { show: false } },
    });
  }
  const flux = surfaceView && options.paths ? r.fields.find((f) => f.vectors) : field;
  if ((view === "Streamlines" || (surfaceView && options.paths)) && flux?.vectors) {
    const flowAxis = surfaceView
      ? p.physics === "wave"
        ? 2
        : p.physics === "heat"
          ? axes.indexOf(p.sink[0])
          : axes.indexOf(p.electrodes)
      : axis;
    const vectors = flux.vectors;
    const peak = Math.max(...flux.values);

    // Project cell vectors by volume before tracing the piecewise linear field.
    const velocity: Vec[] = points.map(() => [0, 0, 0]);
    const count = new Float64Array(points.length);

    cells.forEach((tet, i) =>
      tet.forEach((j) => {
        count[j] += r.volumes[i];
        for (let k = 0; k < 3; k++) velocity[j][k] += vectors[i][k] * r.volumes[i];
      }),
    );
    const step = Math.min(...p.size.map((s, i) => s / grid[i])) * 0.35;
    const paths: Vec[] = [],
      colors: number[] = [];
    const u = (flowAxis + 1) % 3,
      v = (flowAxis + 2) % 3;
    const seeds = surfaceView ? 5 : 6;
    for (let i = 1; i <= seeds; i++)
      for (let j = 1; j <= seeds; j++) {
        const seed: Vec = [0, 0, 0];
        seed[flowAxis] = surfaceView ? 0 : plane;
        seed[u] = p.size[u] * (i / (seeds + 1) - 0.5);
        seed[v] = p.size[v] * (j / (seeds + 1) - 0.5);
        for (const direction of [-1, 1]) {
          let pos = seed;
          for (let s = 0; s < 400; s++) {
            const hit = locate(r, pos);
            if (!hit) break;
            const delta: Vec = [0, 0, 0];
            let magnitude = 0;
            for (let m = 0; m < 4; m++) {
              const node = hit.nodes[m],
                weight = hit.weights[m];
              magnitude += weight * flux.values[node];
              for (let k = 0; k < 3; k++) delta[k] += (weight * velocity[node][k]) / count[node];
            }
            const length = Math.hypot(...delta);
            if (length <= 1e-10 * peak) break;
            paths.push(pos);
            colors.push(magnitude);
            pos = pos.map((x, k) => x + (direction * step * delta[k]) / length) as Vec;
          }
          paths.push([NaN, NaN, NaN]);
          colors.push(low);
        }
      }
    data.push({
      type: "scatter3d",
      mode: "lines",
      ...components(paths),
      line: surfaceView ? { width: 2, color: light ? "#34648e" : "#9fe4ff" } : { width: 4, color: colors, ...scale },
      opacity: surfaceView ? 0.56 : 1,
      hoverinfo: "skip",
    });
  }
  if (probes.length && !geometry)
    data.push({
      type: "scatter3d",
      mode: "markers",
      ...components(probes),
      marker: { size: 5, color: "#ffcb63", line: { width: 2, color: "#182234" } },
      hoverinfo: "skip",
    });
  return { data, layout };
}
