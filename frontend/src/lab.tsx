import { useEffect, useMemo, useRef, useState } from "react";
import { Project, Result, Point, numeric, download } from "./model";
import { palettes, Reference, Palette } from "./analysis";
import { Chart } from "./presets";
import { Check, NumberBox } from "./controls";
import { Download, Printer, Play, Pause } from "lucide-react";

// Rasterize the triangles on an equal-spacing physical grid. No nearest-centroid lookup across interfaces.
function raster(p: Project, data: Result, values: number[], smooth: boolean) {
  const step = Math.max(p.w, p.h) / 224;
  const nx = Math.max(2, Math.round(p.w / step)),
    ny = Math.max(2, Math.round(p.h / step));
  const xs = Array.from({ length: nx }, (_, i) => p.w * ((i + 0.5) / nx - 0.5)),
    ys = Array.from({ length: ny }, (_, i) => p.h * ((i + 0.5) / ny - 0.5));
  const z = ys.map(() => xs.map(() => NaN));
  const nodes = new Float64Array(data.points.length),
    weights = new Float64Array(nodes.length);
  if (smooth)
    data.cells.forEach(([a, b, c], i) => {
      const [x, y] = data.points[a],
        [u, v] = data.points[b],
        [m, n] = data.points[c];
      const area = Math.abs((u - x) * (n - y) - (v - y) * (m - x));
      for (const j of [a, b, c]) {
        weights[j] += area;
        nodes[j] += values[i] * area;
      }
    });
  const range = (a: number, b: number, c: number, n: number, l: number) => [
    Math.max(0, Math.floor((Math.min(a, b, c) / l + 0.5) * n)),
    Math.min(n - 1, Math.ceil((Math.max(a, b, c) / l + 0.5) * n)),
  ];
  data.cells.forEach(([a, b, c], i) => {
    const [x, y] = data.points[a],
      [u, v] = data.points[b],
      [m, n] = data.points[c];
    const [left, right] = range(x, u, m, nx, p.w),
      [bottom, top] = range(y, v, n, ny, p.h);
    const det = (u - x) * (n - y) - (v - y) * (m - x);
    for (let row = bottom; row <= top; row++)
      for (let col = left; col <= right; col++) {
        const r = ((xs[col] - x) * (n - y) - (ys[row] - y) * (m - x)) / det,
          s = ((u - x) * (ys[row] - y) - (v - y) * (xs[col] - x)) / det;
        if (r >= -1e-10 && s >= -1e-10 && r + s <= 1 + 1e-10)
          z[row][col] = smooth
            ? ((1 - r - s) * nodes[a]) / weights[a] + (r * nodes[b]) / weights[b] + (s * nodes[c]) / weights[c]
            : values[i];
      }
  });
  return { x: xs, y: ys, z };
}
export function Lab({
  p,
  data,
  field,
  refRun,
  other,
  light,
  map,
}: {
  p: Project;
  data: Result;
  field: number;
  refRun: Reference | null;
  other: number;
  light: boolean;
  map: Palette;
}) {
  const lab = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const preparePrint = () => {
      const element = lab.current;
      if (!element) return;
      // Preserve the screen dimensions of Plotly's pixel-sized SVG and WebGL layers.
      element.style.setProperty("--plot-width", element.clientWidth + "px");
      element.style.setProperty("--plot-height", element.clientHeight + "px");
      element.style.setProperty("--print-scale", String(Math.min(980 / element.clientWidth, 690 / element.clientHeight)));
    };
    window.addEventListener("beforeprint", preparePrint);
    return () => window.removeEventListener("beforeprint", preparePrint);
  }, []);
  const webgl = useMemo(() => !!document.createElement("canvas").getContext("webgl2"), []);
  const [style, display] = useState("Map"),
    [smooth, interpolate] = useState(false),
    [lines, contour] = useState(false),
    [limits, bounds] = useState<[number, number] | null>(null);
  const [phase, rotate] = useState(0),
    [animate, play] = useState(false),
    [component, vector] = useState("E"),
    [freq, speed] = useState(1);
  const [start, mark] = useState<Point>([-p.w * 0.4, 0]),
    [end, finish] = useState<Point>([p.w * 0.4, 0]),
    [first, begin] = useState(true);
  const [count, levels] = useState(10),
    surface = style === "3D surface",
    cut = style === "Line cut",
    vectors = style === "Phase & vectors";
  const f = data.fields[field],
    mode = Math.max(0, Number(f.name.match(/Mode (\d+)/)?.[1] ?? 1) - 1),
    phasors = data.phasors?.[mode];
  const delta = style === "Difference" || style === "Relative (%)";
  const [low, high] = useMemo(() => [Math.min(...f.values), Math.max(...f.values)], [f]);
  const grid = useMemo(() => {
    const g = raster(p, data, f.values, smooth);
    if (delta && refRun && other >= 0) {
      const ref = raster(p, refRun.data, refRun.data.fields[other].values, smooth);
      const max = Math.max(...refRun.data.fields[other].values.map(Math.abs));
      g.z = g.z.map((row, i) =>
        row.map((v, j) => {
          const a = ref.z[i][j];
          return style === "Difference" ? v - a : Math.abs(a) > max * 1e-9 ? (100 * (v - a)) / Math.abs(a) : NaN;
        }),
      );
    }
    return g;
  }, [data, p, f, smooth, refRun, other, style, delta]);
  const unit = style === "Relative (%)" ? "%" : f.unit;
  const fig = useMemo(() => {
    const max = delta ? Math.max(1e-30, ...grid.z.flat().filter(Number.isFinite).map(Math.abs)) : 0;
    const [min, upper] = limits ?? (delta ? [-max, max] : [low, high]);
    const colors = delta ? ["#215baa", "#eef2f6", "#be3837"] : palettes[map];
    const colorscale = colors.map((c, i) => [i / (colors.length - 1), c]);
    const layout = {
      template: light ? "plotly_white" : "plotly_dark",
      font: { size: 11, color: light ? "#203143" : "#c3d3e7" },
      paper_bgcolor: "transparent",
      plot_bgcolor: "transparent",
      margin: { t: 20, b: 45, l: 64, r: 18 },
      showlegend: false,
      uirevision: style,
      xaxis: { title: { text: "x (µm)" }, gridcolor: "#8794a52e" },
      yaxis: { title: { text: "y (µm)" }, scaleanchor: "x", gridcolor: "#8794a52e" },
      scene: { xaxis: { title: { text: "x (µm)" } }, yaxis: { title: { text: "y (µm)" } }, zaxis: { title: { text: unit } } },
    };
    const traces: object[] = [
      {
        ...grid,
        type: surface ? "surface" : "heatmap",
        colorscale,
        colorbar: { title: { text: unit }, thickness: 13 },
        ...(surface
          ? { cmin: min, cmax: upper, contours: { z: { show: lines, project: { z: lines } } } }
          : { zmin: min, zmax: upper, zsmooth: false }),
        hovertemplate: "x %{x:.4g} µm<br>y %{y:.4g} µm<br>%{z:.5g} " + unit + "<extra></extra>",
      },
    ];
    if (lines && !surface)
      traces.push({
        ...grid,
        type: "contour",
        contours: { coloring: "none" },
        line: { color: "#fefefe", width: 0.8 },
        ncontours: count,
        showscale: false,
        hoverinfo: "skip",
        connectgaps: false,
      });
    if (cut)
      traces.push({
        type: "scatter",
        mode: "lines+markers",
        x: [start[0], end[0]],
        y: [start[1], end[1]],
        line: { color: "#f09538", width: 3 },
      });
    return { data: traces, layout };
  }, [grid, limits, low, high, style, lines, surface, start, end, cut, count, light, map, delta, unit]);
  const frame = useRef<SVGSVGElement>(null);
  useEffect(() => {
    if (!animate || !vectors) return;
    const t = setInterval(() => rotate((v) => (v + 12 * freq) % 360), 60);
    return () => clearInterval(t);
  }, [animate, vectors, freq]);
  const offset = component === "E" ? 0 : 6;
  const scale = useMemo(
    () => Math.max(1e-30, ...(phasors ?? []).map((v) => Math.hypot(v[offset], v[offset + 1], v[offset + 3], v[offset + 4]))),
    [phasors, offset],
  );
  const angle = (phase * Math.PI) / 180;
  const length = Math.hypot(end[0] - start[0], end[1] - start[1]);
  const samples = useMemo(() => {
    if (!cut || !length) return [];
    const segments: number[][] = [];
    data.cells.forEach((cell, i) => {
      const hits: number[] = [];
      cell.forEach((j, k) => {
        const [x, y] = data.points[j],
          [a, b] = data.points[cell[(k + 1) % 3]];
        const dx = end[0] - start[0],
          dy = end[1] - start[1],
          cross = (x - start[0]) * dy - (y - start[1]) * dx,
          cross2 = (a - start[0]) * dy - (b - start[1]) * dx;
        if (cross > 0 === cross2 > 0) return;
        const t = cross / (cross - cross2);
        hits.push(((x + t * (a - x) - start[0]) * dx + (y + t * (b - y) - start[1]) * dy) / length);
      });
      const a = Math.max(0, Math.min(...hits)),
        b = Math.min(length, Math.max(...hits));
      if (b - a > 1e-12 * length) segments.push([a, b, f.values[i]]);
    });
    return segments.sort(([a], [b]) => a - b);
  }, [cut, start, end, f, length, data]);
  async function save() {
    if (vectors && frame.current) {
      download(new XMLSerializer().serializeToString(frame.current), p.name + ".svg");
      return;
    }
    const plot = document.querySelector(".field-lab .js-plotly-plot");
    if (plot) await window.Plotly.downloadImage(plot, { format: "svg", filename: p.name, width: 1300, height: 850 });
  }
  return (
    <div ref={lab} className="field-lab">
      <div className="lab-tools">
        <select
          aria-label="View type"
          value={style}
          onChange={(e) => {
            display(e.target.value);
            bounds(null);
          }}
        >
          {[
            "Map",
            ...(webgl ? ["3D surface"] : []),
            "Line cut",
            ...(phasors ? ["Phase & vectors"] : []),
            ...(other >= 0 ? ["Difference", "Relative (%)"] : []),
          ].map((v) => (
            <option key={v}>{v}</option>
          ))}
        </select>
        {vectors ? (
          <>
            <select aria-label="Vector field" value={component} onChange={(e) => vector(e.target.value)}>
              <option>E</option>
              <option>H</option>
            </select>
            <button onClick={() => play(!animate)}>{animate ? <Pause /> : <Play />}Phase</button>
            <input type="range" min={0} max={359} aria-label="Phase" value={phase} onChange={(e) => rotate(+e.target.value)} />
            {Math.round(phase)}°
            <select aria-label="Speed" value={freq} onChange={(e) => speed(+e.target.value)}>
              <option value=".5">½×</option>
              <option value="1">1×</option>
              <option value="2">2×</option>
            </select>
          </>
        ) : (
          <>
            <Check label="Interpolate" value={smooth} onChange={interpolate} />
            <Check label="Contours" value={lines} onChange={contour} />
            {lines && !surface && (
              <input
                title="Contour count"
                type="range"
                min="2"
                max="30"
                value={count}
                onChange={(e) => levels(+e.target.value)}
              />
            )}
            {!delta && (
              <>
                <NumberBox
                  label="Min"
                  value={limits?.[0] ?? low}
                  max={limits?.[1] ?? high}
                  onChange={(v) => bounds([v, limits?.[1] ?? high])}
                />
                <NumberBox
                  label="Max"
                  min={limits?.[0] ?? low}
                  value={limits?.[1] ?? high}
                  onChange={(v) => bounds([limits?.[0] ?? low, v])}
                />
                <button onClick={() => bounds(null)}>Auto</button>
              </>
            )}
          </>
        )}
        <button onClick={save}>
          <Download />
          SVG
        </button>
        <button onClick={() => window.print()}>
          <Printer />
          PDF
        </button>
      </div>
      <p>
        {!webgl && "3D requires WebGL 2 · "}
        {vectors
          ? "Mode " +
            (mode + 1) +
            " · Re(" +
            component +
            "⊥ exp(−iωt)) · longest arrow scale " +
            numeric(scale) +
            " " +
            (component === "E" ? "V/m" : "A/m")
          : f.name +
            " · " +
            unit +
            " · " +
            (smooth ? "Area-weighted nodal interpolation" : "Sampled cells") +
            (cut
              ? " · Click " + (first ? "start" : "end") + " point. Profile uses raw cells."
              : delta
                ? style === "Difference"
                  ? " · Current − reference"
                  : " · 100 × (current − reference) / |reference| · masked below 10⁻⁹ of peak"
                : "")}
      </p>
      {vectors && phasors ? (
        <svg
          className="vector-view"
          xmlns="http://www.w3.org/2000/svg"
          ref={frame}
          viewBox={[-p.w / 2, -p.h / 2, p.w, p.h].join(" ")}
        >
          <title>
            {p.name + " · Mode " + (mode + 1) + " · " + component + " · " + phase + "° · " + p.w + " × " + p.h + " µm"}
          </title>
          <rect x={-p.w / 2} y={-p.h / 2} width={p.w} height={p.h} fill="#111e30" />
          <g fill="none" stroke="#68849e" strokeWidth={p.w / 900}>
            {p.items.map((s, i) =>
              s.kind === "rectangle" ? (
                <rect key={i} x={s.x - s.w / 2} y={-s.y - s.h / 2} width={s.w} height={s.h} />
              ) : s.kind === "polygon" ? (
                <polygon key={i} points={s.points.map(([x, y]) => [s.x + x * s.w, -s.y - y * s.h].join(",")).join(" ")} />
              ) : (
                <ellipse key={i} cx={s.x} cy={-s.y} rx={s.w / 2} ry={s.h / 2} />
              ),
            )}
          </g>
          {phasors.map((v, i) => {
            if (i % Math.ceil(phasors.length / 600)) return null;
            const [x, y] = [0, 1].map((k) => data.cells[i].reduce((a, j) => a + data.points[j][k] / 3, 0));
            const [u, w] = [offset, offset + 1].map((k) => (v[k] * Math.cos(angle) + v[k + 3] * Math.sin(angle)) / scale);
            const l = (Math.hypot(u, w) * Math.max(p.w, p.h)) / 20;
            return (
              <path
                key={i}
                fill="none"
                stroke="#77e1f4"
                strokeWidth={p.w / 800}
                transform={"translate(" + x + " " + -y + ") rotate(" + (-Math.atan2(w, u) * 180) / Math.PI + ")"}
                d={"M0 0H" + l + "l" + -l * 0.3 + " " + l * 0.2 + "M" + l + " 0l" + -l * 0.3 + " " + -l * 0.2}
              />
            );
          })}
        </svg>
      ) : (
        <Chart
          fig={fig}
          click={
            cut
              ? ({ x, y }) => {
                  (first ? mark : finish)([x, y]);
                  begin(!first);
                }
              : undefined
          }
        />
      )}
      {cut && (
        <>
          <div className="row">
            {length.toFixed(5)} µm
            <button
              onClick={() =>
                download(["start_um,end_um,value_" + unit, ...samples.map((row) => row.join(","))].join("\n"), "line.csv")
              }
            >
              Export cut
            </button>
          </div>
          <svg viewBox="0 0 1000 90" preserveAspectRatio="none" className="cut">
            {samples.map(([a, b, v], i) => (
              <line
                key={i}
                x1={(a / length) * 1000}
                x2={(b / length) * 1000}
                y1={86 - ((v - low) / (high - low || 1)) * 82}
                y2={86 - ((v - low) / (high - low || 1)) * 82}
                stroke="var(--blue)"
                strokeWidth="2"
              />
            ))}
          </svg>
        </>
      )}
    </div>
  );
}
