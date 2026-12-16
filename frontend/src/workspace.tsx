import { useState, useRef, useEffect, ReactNode } from "react";
import {
  Box,
  MousePointer2,
  RectangleHorizontal,
  Circle,
  Hexagon,
  Hand,
  Undo2,
  Redo2,
  Plus,
  Minus,
  Maximize,
  Play,
  Square,
  Download,
  Layers,
  Magnet,
  ChartNoAxesCombined,
  Orbit,
  Scan,
  Triangle,
  SlidersHorizontal,
  ArrowRight,
  ChevronRight,
  PanelLeft,
  PanelRight,
  Grid2X2,
  DraftingCompass,
  ChartSpline,
  Library,
} from "lucide-react";
import {
  Project,
  Result,
  Selection,
  Curve,
  Point,
  View,
  Tool,
  color,
  title,
  item,
  tidyShape,
  download,
  clamp,
  csv,
} from "./model";
import { Properties, Check } from "./controls";
import { Drawing } from "./drawing";
import { run, parameterList, Scan as SweepData } from "./solver";
import { catalog, ExampleName } from "./catalog";
import { previews } from "./previews";
import { Sweep } from "./scan";
const tools = {
  select: MousePointer2,
  rectangle: RectangleHorizontal,
  circle: Circle,
  ellipse: Circle,
  polygon: Hexagon,
  pan: Hand,
};
type Props = {
  initial: Project;
  active: boolean;
  light: boolean;
  change: (p: Project) => void;
  examples: () => void;
  launch: (name: ExampleName) => void;
  save: (p: Project) => void;
};
export function Workspace({ initial, active, light, change, examples, launch, save }: Props) {
  const [p, set] = useState(initial),
    [node, select] = useState<Selection>("domain"),
    [tool, setTool] = useState<Tool>("select"),
    [view, show] = useState<View>("design");
  const [result, data] = useState<Result | null>(null),
    [field, setField] = useState(0),
    [point, probe] = useState<Point | null>(null),
    [pin, setPin] = useState<Curve | null>(null);
  const [vertical, direction] = useState(false),
    [snap, snapping] = useState(true),
    [overlay, setOverlay] = useState(false),
    [zoom, zoomTo] = useState(1),
    [fit, reset] = useState(0);
  const [progress, setProgress] = useState(""),
    [error, message] = useState(""),
    [scan, setScan] = useState<SweepData | null>(null);
  const [left, toggleLeft] = useState(true),
    [right, toggleRight] = useState(true);
  const history = useRef<Project[]>([]),
    future = useRef<Project[]>([]),
    worker = useRef<AbortController | null>(null);
  const busy = !!progress;
  const shape = typeof node === "number" ? p.items[node] : null;
  useEffect(() => {
    set((old) => (old.name === initial.name ? old : { ...old, name: initial.name }));
  }, [initial.name]);
  function cancel() {
    worker.current?.abort();
    worker.current = null;
    setProgress("");
  }
  useEffect(
    () => () => {
      worker.current?.abort();
      worker.current = null;
    },
    [],
  );
  function update(next: Project, selection: Selection = node, record = true) {
    if (next.items.length > 24) return message("Use up to 24 shapes.");
    if (record) {
      history.current.push(p);
      if (history.current.length > 80) history.current.shift();
      future.current = [];
    }
    cancel();
    data(null);
    setScan(null);
    probe(null);
    setField(0);
    message("");
    setTool("select");
    select(selection === "result" ? "domain" : selection);
    if (view !== "mesh" || selection !== "mesh") show("design");
    set(next);
    change(next);
  }
  function edit(fn: (draft: Project) => void) {
    const next = structuredClone(p);
    fn(next);
    update(next);
  }
  function undo(redo = false) {
    const next = (redo ? future : history).current.pop();
    if (!next) return;
    (redo ? history : future).current.push(p);
    update(next, "domain", false);
  }
  function remove() {
    if (typeof node !== "number") return;
    const next = structuredClone(p),
      [old] = next.items.splice(node, 1);
    if (old.op === "layer" && next.items[node]) next.items[node].op = "layer";
    update(next, "domain");
  }
  function duplicate() {
    if (!shape) return;
    const next = structuredClone(p),
      s = structuredClone(shape);
    s.name = (s.name + " copy").slice(0, 40);
    s.x += 0.06 * p.w;
    s.y += 0.06 * p.h;
    next.items.push(tidyShape(next, s));
    update(next, next.items.length - 1);
  }
  function quick() {
    const next = structuredClone(p);
    next.items.push(item(next, "rectangle", 0, 0, p.w * 0.28, p.h * 0.18));
    update(next, next.items.length - 1);
  }
  function fitView() {
    zoomTo(1);
    reset((v) => v + 1);
  }
  async function calculate(action: "mesh" | "solve", sweep?: { key: string; start: number; end: number; count: number }) {
    if (worker.current) return;
    const job = new AbortController();
    worker.current = job;
    message("");
    setProgress("Preparing model");
    try {
      if (sweep) {
        const param = parameterList(p).find((x) => x.key === sweep.key)!;
        setScan(null);
        const series: SweepData = { key: param.key, unit: param.unit, labels: [], rows: [] };
        for (let i = 0; i < sweep.count; i++) {
          const v = sweep.start + ((sweep.end - sweep.start) * i) / (sweep.count - 1);
          const copy = structuredClone(p);
          param.set(copy, v);
          const report = (stage: string) => setProgress(i + 1 + "/" + sweep.count + " · " + stage);
          report("Starting");
          const out = await run(copy, "solve", job.signal, report);
          if (job.signal.aborted) return;
          if (!out.observables.length) throw Error("No numeric observables for this model.");
          series.labels = out.observables.map(([k]) => k);
          series.rows.push([v, ...out.observables.map(([, n]) => n)]);
          setScan({ ...series, rows: series.rows.slice() });
        }
        return;
      }
      const out = await run(p, action, job.signal, setProgress);
      if (job.signal.aborted) return;
      const dest = action === "solve" ? "result" : "mesh";
      data(out);
      setField(
        p.physics.electric === "static"
          ? Math.max(
              0,
              out.fields.findIndex((f) => f.name === "Electric field"),
            )
          : 0,
      );
      probe(null);
      if (!pin) direction(out.fields[0]?.name === "Temperature");
      select(dest);
      show(dest);
      setTool("select");
      toggleRight(true);
      fitView();
    } catch (e) {
      if (!job.signal.aborted) message((e as Error).message);
    } finally {
      if (worker.current === job) {
        worker.current = null;
        setProgress("");
      }
    }
  }
  useEffect(() => {
    if (!active || view !== "mesh" || result || busy || error) return;
    const timer = setTimeout(() => calculate("mesh"), 400);
    return () => clearTimeout(timer);
  }, [active, p, view, result, error]);
  function choose(n: Selection) {
    message("");
    setTool("select");
    toggleRight(true);
    if (n === "result" && !result?.fields.length) {
      calculate("solve");
      return;
    }
    if (n === "mesh" && !result) {
      select(n);
      show("mesh");
      calculate("mesh");
      return;
    }
    show(n === "mesh" || n === "result" ? n : "design");
    select(n);
  }
  function resize(e: React.PointerEvent, edge: "left" | "right") {
    const root = document.documentElement;
    const move = (event: PointerEvent) => {
      const px = clamp(
        edge === "left" ? event.clientX : innerWidth - event.clientX,
        edge === "left" ? 206 : 285,
        innerWidth * 0.32,
      );
      root.style.setProperty("--" + edge, px + "px");
      localStorage.setItem("optifem-" + edge, String(px));
    };
    e.currentTarget.setPointerCapture(e.pointerId);
    e.currentTarget.addEventListener("pointermove", move as EventListener);
    const target = e.currentTarget;
    target.addEventListener("lostpointercapture", () => target.removeEventListener("pointermove", move as EventListener), {
      once: true,
    });
  }
  useEffect(() => {
    if (!active) return;
    const key = (e: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if ((e.target as HTMLElement).matches("input,textarea,select")) return;
      const mod = e.ctrlKey || e.metaKey,
        k = e.key.toLowerCase();
      if (mod && k === "s") {
        e.preventDefault();
        save(p);
      } else if (mod && k === "z") {
        e.preventDefault();
        undo(e.shiftKey);
      } else if (mod && k === "d") {
        e.preventDefault();
        duplicate();
      } else if (mod && k === "enter") {
        e.preventDefault();
        calculate("solve");
      } else if (k === "escape" && busy) cancel();
      else if (!mod && tool !== "polygon" && ["delete", "backspace"].includes(k)) remove();
      else if (!mod && view === "design" && ["v", "r", "c", "e", "p", "h"].includes(k))
        setTool(({ v: "select", r: "rectangle", c: "circle", e: "ellipse", p: "polygon", h: "pan" } as Record<string, Tool>)[k]);
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  function row(id: Selection, label: string, icon: ReactNode, hint?: string) {
    return (
      <button
        key={id}
        className={"tree-row " + (node === id ? "active " : "") + (typeof id === "number" ? "child" : "")}
        onClick={() => choose(id)}
      >
        {icon}
        <span>{label}</span>
        <small>{hint}</small>
      </button>
    );
  }
  const activePhysics = [
    p.physics.electric === "current" ? "DC" : p.physics.electric === "static" ? "ES" : "",
    p.physics.heat ? "Heat" : "",
    p.physics.optical ? "EM" : "",
  ].filter(Boolean);
  const heading = shape?.name ?? (node === "boundary" ? "Boundaries" : node === "result" ? "Results" : title(String(node)));
  const welcome = !p.items.length && view === "design" && node === "domain" && tool === "select";
  const hint =
    view === "result"
      ? "Click the field to position the probe"
      : view === "mesh"
        ? "Inspect element boundaries before solving"
        : tool === "polygon"
          ? "Click vertices in order. Click the first point to close."
          : tool === "pan"
            ? "Drag the canvas to pan"
            : tool !== "select"
              ? "Drag to draw or click once to place"
              : shape
                ? "Drag to move · Corner handles resize"
                : "Choose a drawing tool to add a region";
  return (
    <div hidden={!active} className={"workspace " + (!left ? "left-off " : "") + (!right ? "right-off" : "")}>
      <div className="workflow">
        <button className="icon panel-toggle" title="Toggle model" onClick={() => toggleLeft(!left)}>
          <PanelLeft />
        </button>
        <div className="grow" />
        <div className="steps">
          {(["design", "mesh", "result"] as const).map((v, i) => (
            <button
              key={v}
              data-view={v}
              aria-pressed={v === view}
              disabled={busy || (v === "result" && !result?.fields.length)}
              title={v === "result" && !result?.fields.length ? "Run a study to view results" : undefined}
              className={view === v ? "active" : ""}
              onClick={() => choose(v === "design" ? "domain" : v)}
            >
              {i === 0 ? <DraftingCompass /> : i === 1 ? <Triangle /> : <ChartSpline />}
              {["Geometry", "Mesh", "Results"][i]}
            </button>
          ))}
        </div>
        <div className="grow" />
        <button
          className={busy ? "stop" : "primary"}
          id={active ? "solve" : undefined}
          onClick={() => (busy ? cancel() : calculate("solve"))}
        >
          {busy ? (
            <>
              <Square />
              Stop
            </>
          ) : (
            <>
              <Play />
              Run study
            </>
          )}
        </button>
        <button className="icon panel-toggle" title="Toggle properties" onClick={() => toggleRight(!right)}>
          <PanelRight />
        </button>
      </div>
      <main>
        <nav className="dock">
          <div className="dock-title">
            Model{" "}
            <small>
              {p.items.length} {p.items.length === 1 ? "region" : "regions"}
            </small>
          </div>
          <div className="tree">
            <h4>Geometry</h4>
            {row("domain", "Domain", <Box />, p.w + " × " + p.h + " µm")}
            {p.items.map((s, i) => {
              const Icon = tools[s.kind];
              return row(
                i,
                s.name,
                <Icon style={{ color: color(i) }} />,
                s.op !== "layer" ? s.op : p.physics.optical ? "n " + s.mat.n : "",
              );
            })}
            {!p.items.length && <p className="empty">No regions yet</p>}
            <h4>Simulation</h4>
            {row("physics", "Physics", <Orbit />, activePhysics.join(" · "))}
            {row("boundary", "Boundaries", <Scan />)}
            {row("mesh", "Mesh", <Triangle />, String(p.study.res))}
            {row("study", "Study", <SlidersHorizontal />, p.physics.optical ? p.study.wavelength + " nm" : "Steady")}
            <h4>Analysis</h4>
            {row("sweep", "Sweep", <ChartNoAxesCombined />, scan ? scan.rows.length + " samples" : "")}
            {result?.fields.length ? row("result", "Results", <Layers />) : null}
          </div>
          <button className="new-example" onClick={examples}>
            <Library />
            Example library
            <ChevronRight />
          </button>
        </nav>
        <div className="splitter" onPointerDown={(e) => resize(e, "left")} />
        <div className="stage">
          <div className="tools" role="group" aria-label="Canvas tools">
            {view === "design" ? (
              <>
                {(Object.keys(tools) as Tool[]).map((id, i) => {
                  const Icon = tools[id];
                  return (
                    <button
                      key={id}
                      data-action={id}
                      title={title(id) + " (" + "VRCEPH"[i] + ")"}
                      aria-label={title(id)}
                      className={(tool === id ? "active " : "") + id}
                      onClick={() => {
                        setTool(id);
                        message("");
                      }}
                    >
                      <Icon />
                      {id !== "pan" && <span>{title(id)}</span>}
                    </button>
                  );
                })}
                <div className="grow" />
                <button
                  className={snap ? "active" : ""}
                  aria-pressed={snap}
                  title="Snap to grid · Hold Alt to bypass"
                  onClick={() => snapping(!snap)}
                >
                  <Magnet />
                  Snap
                </button>
              </>
            ) : view === "mesh" ? (
              <>
                <Grid2X2 />
                Triangular mesh
                <div className="grow" />
                <button onClick={() => calculate("mesh")}>Regenerate</button>
              </>
            ) : (
              result && (
                <>
                  <select
                    aria-label="Field"
                    id={active ? "field" : undefined}
                    value={field}
                    onChange={(e) => setField(+e.target.value)}
                  >
                    {result.fields.map((f, i) => (
                      <option key={f.name} value={i}>
                        {f.name}
                      </option>
                    ))}
                  </select>
                  <Check label="Mesh" value={overlay} onChange={setOverlay} />
                  <div className="grow" />
                  <button onClick={() => download(csv(result), p.name + ".csv")}>
                    <Download />
                    CSV
                  </button>
                </>
              )
            )}
          </div>
          <div className="viewport">
            <Drawing
              key={fit}
              active={active}
              project={p}
              selected={node}
              view={view}
              tool={tool}
              snap={snap}
              light={light}
              zoom={zoom}
              fieldIndex={field}
              data={result}
              point={point}
              vertical={vertical}
              showMesh={overlay}
              busy={busy}
              commit={update}
              select={choose}
              probe={probe}
              message={message}
              cancel={() => setTool("select")}
            />
            {welcome && (
              <div className="welcome">
                <h1>Start a cross section</h1>
                <p>Drag a shape on the grid or start with a model.</p>
                <div className="row">
                  <button id={active ? "quick" : undefined} className="primary" onClick={quick}>
                    <Plus />
                    Add rectangle
                  </button>
                  <button onClick={examples}>
                    All examples <ArrowRight />
                  </button>
                </div>
                <div className="featured">
                  {catalog.slice(0, 3).map(([name]) => (
                    <button key={name} onClick={() => launch(name)}>
                      <img src={previews[name]} alt="" />
                      {name}
                    </button>
                  ))}
                </div>
              </div>
            )}
            {busy && (
              <div className="progress" role="status">
                <i />
                {progress}
              </div>
            )}
          </div>
          <div className="under">
            <button aria-label="Undo" disabled={!history.current.length} onClick={() => undo()}>
              <Undo2 />
            </button>
            <button aria-label="Redo" disabled={!future.current.length} onClick={() => undo(true)}>
              <Redo2 />
            </button>
            <div className="grow" />
            <button title="Zoom out" onClick={() => zoomTo(Math.max(0.5, zoom / 1.25))}>
              <Minus />
            </button>
            <button onClick={fitView} title="Fit view">
              {Math.round(zoom * 100)}%
            </button>
            <button title="Zoom in" onClick={() => zoomTo(Math.min(6, zoom * 1.25))}>
              <Plus />
            </button>
            <button onClick={fitView} title="Reset view">
              <Maximize />
            </button>
          </div>
        </div>
        <div className="splitter" onPointerDown={(e) => resize(e, "right")} />
        <aside className="dock">
          <div className="dock-title">
            {heading}
            <small>Properties</small>
          </div>
          {node === "sweep" ? (
            <Sweep
              project={p}
              busy={busy}
              execute={(key, start, end, count) => calculate("solve", { key, start, end, count })}
              scan={scan}
            />
          ) : (
            <Properties
              key={node}
              node={node}
              p={p}
              choose={choose}
              edit={edit}
              duplicate={duplicate}
              remove={remove}
              mesh={() => calculate("mesh")}
              result={result}
              field={field}
              point={point}
              vertical={vertical}
              direction={direction}
              pin={pin}
              setPin={setPin}
            />
          )}
        </aside>
      </main>
      <footer>
        <span id={active ? "state" : undefined}>
          {progress || (result?.fields.length ? "Solved" : result ? "Mesh ready" : "Ready")}
        </span>
        <span className="hint">{hint}</span>
        <div className="grow" />
        {result && (
          <small>
            {result.cells.length.toLocaleString()} triangles {result.seconds ? " · " + result.seconds.toFixed(2) + " s" : ""}
          </small>
        )}
        <button
          id={active ? "next" : undefined}
          onClick={() =>
            view === "result"
              ? choose("domain")
              : view === "mesh"
                ? calculate("solve")
                : node === "physics"
                  ? choose("boundary")
                  : node === "boundary" || node === "study"
                    ? choose("mesh")
                    : choose("physics")
          }
        >
          {view === "result"
            ? "Edit geometry"
            : view === "mesh"
              ? "Run study"
              : node === "physics"
                ? "Set boundaries"
                : node === "boundary" || node === "study"
                  ? "Preview mesh"
                  : "Choose physics"}
          <ArrowRight />
        </button>
      </footer>
      {error && (
        <button className="alert" role="alert" onClick={() => message("")}>
          {error} ×
        </button>
      )}
    </div>
  );
}
