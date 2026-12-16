import { useEffect, useRef, useState } from "react";
import { Play, Download, Pin } from "lucide-react";
import { NumberBox, Group, Choice, Check } from "./controls";
import { download } from "./model";
type Settings = { preset: string; [key: string]: string | number };
export type Study = { optifem: 1; settings: Settings };
type Figure = { data: object[]; layout: object };
type Output = {
  field: Figure;
  profile: Figure;
  curves: object[];
  title: string;
  quantity: string;
  quantities: string[];
  metrics: [string, string][];
  indices: number[];
  csv: string;
};
type Position = { x: number; y: number; z?: number; data?: { meta?: number; type?: string } };
type PlotAPI = {
  toImage: (el: Element, options: object) => Promise<string>;
  downloadImage: (el: Element, options: object) => Promise<void>;
  react: (el: HTMLElement, data: object[], layout: object, config: object) => Promise<void>;
  purge: (el: HTMLElement) => void;
  Plots: { resize: (el: HTMLElement) => void };
};
declare global {
  interface Window {
    Plotly: PlotAPI;
  }
}
let script: Promise<PlotAPI> | undefined;
export function Chart({
  fig,
  click,
  interactive = false,
}: {
  fig: Figure;
  interactive?: boolean;
  click?: (p: Position) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const camera = useRef<object | null>(null);
  const onPoint = useRef(click);
  onPoint.current = click;
  useEffect(() => {
    const el = ref.current!;
    return () => {
      if (interactive) window.Plotly?.purge(el);
    };
  }, [interactive]);
  useEffect(() => {
    const el = ref.current! as HTMLDivElement & { on: (key: string, fn: (event: { points: Position[] }) => void) => void };
    let disposed = false;
    const handlePoint = ({ points }: { points: Position[] }) => {
      if (points[0]) onPoint.current?.(points[0]);
    };
    const obs = new ResizeObserver(() => {
      if (el.clientWidth) window.Plotly.Plots.resize(el);
    });
    script ??= new Promise((resolve) => {
      const s = document.createElement("script");
      s.src = "/plotly.js";
      s.onload = () => resolve(window.Plotly);
      document.head.appendChild(s);
    });
    script
      .then(async (api) => {
        if (disposed) return;
        const layout = fig.layout as { scene?: object };
        const current =
          layout.scene && camera.current ? { ...layout, scene: { ...layout.scene, camera: camera.current } } : layout;
        await api.react(
          el,
          fig.data,
          { ...current, autosize: true, height: undefined, width: undefined },
          { displaylogo: false, scrollZoom: true, ...(interactive ? { displayModeBar: false } : {}) },
        );
        if (disposed) return;
        obs.observe(el);
        if (click) el.on("plotly_click", handlePoint);
      })
      .catch(() => {
        if (!disposed) el.textContent = "Plot unavailable. Select Map or check WebGL support.";
      });
    return () => {
      disposed = true;
      obs.disconnect();
      if (interactive) {
        (el as HTMLElement & { removeListener?: (key: string, fn: typeof handlePoint) => void }).removeListener?.(
          "plotly_click",
          handlePoint,
        );
        return;
      }
      camera.current = (el as HTMLElement & { layout?: { scene?: { camera?: object } } }).layout?.scene?.camera ?? null;
      window.Plotly?.purge(el);
    };
  }, [fig]);
  return <div className="chart" ref={ref} />;
}
const opts = (names: string[]) => Object.fromEntries(names.map((v) => [v, v]));
export function Preset({
  doc,
  active,
  light,
  change,
}: {
  doc: Study;
  active: boolean;
  light: boolean;
  change: (doc: Study, dirty: boolean) => void;
}) {
  const [library, set] = useState<Record<string, { settings: Settings; symmetries: string[] }>>({});
  const [out, result] = useState<Output>(),
    [busy, wait] = useState(false),
    [error, warn] = useState("");
  const [comparison, pin] = useState<{ key: string; curves: object[]; caption: string }>();
  const [options, view] = useState({
    quantity: "",
    part: "Magnitude",
    direction: "Auto",
    overlays: ["Core"],
    mode: 0,
    probe: null as Position | null,
  });
  const [solved, solve] = useState<Study>();
  const s = doc.settings,
    n = s.preset,
    eme = n === "EME cavity",
    fiber = n === "Step-index fiber",
    heated = n === "Heated strip",
    pockels = n === "Pockels strip";
  useEffect(() => {
    fetch("/api/examples")
      .then((r) => r.json())
      .then((data) => {
        set(data);
        if (!s.order) change({ optifem: 1, settings: data[n].settings }, false);
      })
      .catch(() => warn("Cannot load examples."));
  }, []);
  useEffect(() => {
    if (!solved) return;
    const controller = new AbortController();
    wait(true);
    warn("");
    fetch("/api/section/preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...solved, ...options, light }),
      signal: controller.signal,
    })
      .then((r) => r.json())
      .then((data) => {
        if (data.error) throw Error(data.error);
        if (!controller.signal.aborted) result(data);
      })
      .catch((e) => {
        if (!controller.signal.aborted) warn(e.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) wait(false);
      });
    return () => controller.abort();
  }, [solved, options, light]);
  function edit(settings: Settings) {
    solve(undefined);
    result(undefined);
    wait(false);
    warn("");
    change({ optifem: 1, settings }, true);
  }
  function num(k: string, label: string, unit = "") {
    return (
      <NumberBox
        label={label}
        unit={unit}
        value={+s[k]}
        integer={["count", "resolution"].includes(k)}
        onChange={(v) => edit({ ...s, [k]: v })}
      />
    );
  }
  const key = [eme ? "ports" : out?.quantity, options.part, options.direction, options.overlays.includes("Log")].join("/");
  const compare = comparison?.key === key;
  return (
    <div hidden={!active} className="workspace">
      <div className="workflow">
        Preset studio
        <div className="grow" />
        <button
          className="primary"
          disabled={!s.order || busy}
          onClick={() => {
            view({ ...options, quantity: "", mode: 0, probe: null });
            solve({ ...doc });
          }}
        >
          <Play />
          {busy ? "Solving…" : "Run study"}
        </button>
      </div>
      <main className="presets">
        <aside className="dock">
          {library[n] && (
            <>
              <Group name="Model">
                <select aria-label="Preset" value={n} onChange={(e) => edit(library[e.target.value].settings)}>
                  {Object.keys(library).map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
                {num("width", fiber ? "Core radius" : "Width", "µm")}
                {num("height", fiber ? "Outer radius" : "Height", "µm")}
                {n !== "Silicon strip" &&
                  !fiber &&
                  num("gap", eme ? "Length" : heated || pockels ? "Bias" : "Gap", heated || pockels ? "V" : "µm")}
                {num("core", "Core index")}
                {num("cladding", "Cladding index")}
              </Group>
              {heated && (
                <Group name="Coupling">
                  {num("sigma", "Core σ", "S/m")}
                  {num("kappa", "Core k", "W/m/K")}
                  {num("dndt", "dn/dT", "1/K")}
                </Group>
              )}
              {pockels && (
                <Group name="Coupling">
                  {num("epsilon", "Static εᵣ")}
                  {num("r11", "r₁₁", "pm/V")}
                </Group>
              )}
              <Group name="Study">
                {num("wavelength", "Wavelength", "nm")}
                {num("target", "Target index")}
                {num("count", "Modes")}
                {num("resolution", "Resolution")}
                <Choice
                  label="Order"
                  choices={{ 1: "Linear", 2: "Quadratic" }}
                  value={String(s.order)}
                  onChange={(v) => edit({ ...s, order: +v })}
                />
                <Choice
                  label="Symmetry"
                  value={String(s.symmetry)}
                  choices={opts(library[n].symmetries)}
                  onChange={(v) => edit({ ...s, symmetry: v })}
                />
              </Group>
            </>
          )}
        </aside>
        <div className="charts">
          {error ? (
            <p role="alert">{error}</p>
          ) : out ? (
            <>
              <Chart fig={out.field} click={eme ? undefined : (probe) => view({ ...options, probe })} />
              <h3>{out.title}</h3>
              <Chart
                fig={
                  compare
                    ? {
                        ...out.profile,
                        data: [
                          ...out.profile.data,
                          ...comparison.curves.map((c) => ({
                            ...c,
                            mode: "lines",
                            line: { dash: "dash", color: "#ecad61" },
                            showlegend: false,
                          })),
                        ],
                      }
                    : out.profile
                }
              />
            </>
          ) : (
            <div className="placeholder">
              <h1>{n}</h1>
              {busy ? "Solving…" : "Set the model parameters and run the study."}
            </div>
          )}
        </div>
        <aside className="dock">
          {out && (
            <>
              <Group name="Results">
                <Choice
                  label="Mode"
                  value={String(options.mode)}
                  choices={Object.fromEntries(out.indices.map((x, i) => [i, i + 1 + " · " + x.toFixed(7)]))}
                  onChange={(v) => view({ ...options, mode: +v })}
                />
                <Choice
                  label="Field"
                  value={out.quantity}
                  choices={opts(out.quantities)}
                  onChange={(quantity) => view({ ...options, quantity })}
                />
                <Choice
                  label="Component"
                  value={options.part}
                  choices={opts(["Magnitude", "Real", "Imaginary", "Phase"])}
                  onChange={(part) => view({ ...options, part })}
                />
                {["Mesh", "Core", "Log"].map((k) => (
                  <Check
                    key={k}
                    label={k}
                    value={options.overlays.includes(k)}
                    onChange={(v) =>
                      view({ ...options, overlays: v ? [...options.overlays, k] : options.overlays.filter((x) => x !== k) })
                    }
                  />
                ))}
                {out.metrics.map(([k, v]) => (
                  <div key={k} className="metric">
                    {k}
                    <b>{v}</b>
                  </div>
                ))}
              </Group>
              <Group name="Profile">
                {!eme && (
                  <Choice
                    label="Direction"
                    value={options.direction}
                    choices={opts(["Auto", "Horizontal", "Vertical"])}
                    onChange={(direction) => view({ ...options, direction })}
                  />
                )}
                <button onClick={() => pin(comparison ? undefined : { key, curves: out.curves, caption: n + " · " + out.title })}>
                  <Pin />
                  {comparison ? "Unpin" : "Pin profile"}
                </button>
                {comparison && <p>{comparison.caption}</p>}
                <button onClick={() => download(out.csv, n + ".csv")}>
                  <Download />
                  Export CSV
                </button>
              </Group>
            </>
          )}
        </aside>
      </main>
    </div>
  );
}
