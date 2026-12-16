import { Mode, Modes, physicsKind, PhysicsMark } from "./modes";
import { Modal } from "./controls";
import { Materials, ArrayTool, Parameters } from "./design";
import { Dock, useStudies, pythonScript } from "./studies";
import { Lab } from "./lab";
import { resolve } from "./parameters";
import {
  Eye,
  EyeOff,
  Lock,
  Unlock,
  Command,
  Ruler,
  FlaskConical,
  Braces,
  Palette as Paint,
  Copy,
  ClipboardPaste,
  Group as Bundle,
  ArrowUp,
  ArrowDown,
} from "lucide-react";
import { Shape, faces, numeric } from "./model";
let clipboard: Shape[] = [];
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
  Magnet,
  ChartNoAxesCombined,
  Orbit,
  Scan,
  SlidersHorizontal,
  PanelLeft,
  Grid2X2,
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
import { Profile, Results, Reference, Palette, palettes } from "./analysis";
import { Focus, ImageDown, Grid3x3, Tags, Camera, ScanLine } from "lucide-react";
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
  launch: (name: ExampleName) => void;
  save: (p: Project) => void;
};
export function Workspace({ initial, active, light, change, launch, save }: Props) {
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
  const [left, toggleLeft] = useState(true);
  const [reference, keep] = useState<Reference | null>(null),
    [runId, numberRun] = useState(0),
    [paired, pair] = useState(true);
  const [palette, recolor] = useState<Palette | "Auto">("Auto"),
    [log, setLog] = useState(false),
    [outlines, outline] = useState(false);
  const [labels, label] = useState(true),
    [grid, showGrid] = useState(true),
    [focus, expand] = useState(false);
  const studies = useStudies();
  const [category, dropdown] = useState("");
  const [media, assigning] = useState(false);
  const mode: Mode =
    view === "mesh"
      ? "Mesh"
      : view === "result"
        ? "Results"
        : node === "physics" || node === "boundary"
          ? "Physics"
          : node === "study" || node === "sweep"
            ? "Study"
            : media
              ? "Materials"
              : "Geometry";
  function go(m: Mode) {
    expand(false);
    toggleLeft(true);
    assigning(m === "Materials");
    if (m === "Results" && !result?.fields.length) {
      if (studies.runs.length) panel("Runs");
      else {
        choose("study");
        message("Run a study to inspect results.");
      }
      return;
    }
    choose(
      m === "Mesh"
        ? "mesh"
        : m === "Results"
          ? "result"
          : m === "Physics"
            ? "physics"
            : m === "Study"
              ? "study"
              : typeof node === "number"
                ? node
                : "domain",
    );
  }
  const [dialog, open] = useState(""),
    [extra, multi] = useState<number[]>([]),
    [edge, highlight] = useState(-1),
    [cell, inspect] = useState(-1);
  const [tab, panel] = useState(""),
    [menu, popup] = useState<Point | null>(null),
    [query, search] = useState("");
  const [measuring, measure] = useState(false),
    [distance, read] = useState("");
  const [swap, flip] = useState(localStorage.getItem("layout") === "right");
  const [keys, assign] = useState<Record<string, string>>(() => JSON.parse(localStorage.getItem("custom-keys") || "{}"));
  const ids = typeof node === "number" ? [...new Set([node, ...extra])].filter((i) => p.items[i]).sort((a, b) => a - b) : [];
  const locked = ids.some((i) => p.items[i].locked);
  function pick(list: number[], append = false) {
    const all = append ? [...ids.filter((i) => !list.includes(i)), ...list.filter((i) => !ids.includes(i))] : list;
    choose(all.at(-1) ?? "domain");
    multi(all.slice(0, -1));
  }
  function materials() {
    if (ids.some((i) => p.items[i].op !== "layer")) return message("Select the base layer to assign a material.");
    if (locked) return message("Unlock the selection first.");
    open("Materials");
  }
  function copySelection() {
    if (ids.length) clipboard = structuredClone(ids.map((i) => p.items[i]));
  }
  function paste() {
    if (!clipboard.length) return message("Copy a region first.");
    const next = structuredClone(p);
    for (const s of structuredClone(clipboard)) {
      delete s.group;
      delete s.bind;
      delete s.locked;
      delete s.hidden;
      if (!next.items.length) s.op = "layer";
      s.x += p.w * 0.04;
      s.y += p.h * 0.04;
      s.name = (s.name + " copy").slice(0, 40);
      next.items.push(tidyShape(next, s));
    }
    update(next, next.items.length - 1);
  }
  function changeOrder(offset: number) {
    if (typeof node !== "number" || locked) return;
    const dest = node + offset;
    if (!p.items[dest] || p.items[dest].locked) return;
    const next = structuredClone(p);
    next.items.splice(dest, 0, ...next.items.splice(node, 1));
    if (next.items[0].op !== "layer") return message("The first region must be a layer.");
    update(next, dest);
  }
  function arrange() {
    if (locked) return;
    const ungroup = ids.every((i) => p.items[i].group === p.items[ids[0]].group) && !!p.items[ids[0]]?.group;
    const tag = crypto.randomUUID();
    edit((d) =>
      ids.forEach((i) => {
        if (ungroup) delete d.items[i].group;
        else d.items[i].group = tag;
      }),
    );
  }
  function restore(entry: Reference) {
    update(structuredClone(entry.project), "domain");
    data(entry.data);
    numberRun(entry.run);
    select("result");
    show("result");
    probe(null);
    fitView();
    panel("");
  }
  function library() {
    open("Commands");
    search("");
  }
  const actions: Record<string, () => void> = {
    Parameters: () => open("Parameters"),
    Materials: materials,
    Boundaries: () => choose("boundary"),
    Physics: () => choose("physics"),
    "Study settings": () => choose("study"),
    "Preview mesh": () => choose("mesh"),
    "Run study": () => calculate("solve"),
    "Queue configuration": () => {
      studies.queue((v) => [...v, structuredClone(p)]);
      panel("Queue");
    },
    "Study runs": () => panel("Runs"),
    Diagnostics: () => panel("Diagnostics"),
    "Undo history": () => panel("Undo history"),
    "Extrude in 3D": () => {
      if ([p.bg, ...p.items.map((s) => s.mat)].some((m) => m.tensor))
        return message("3D material transfer requires scalar indices.");
      const key = crypto.randomUUID();
      localStorage.setItem("extrude-" + key, JSON.stringify(p));
      window.open("/?volume&extrude=" + key, "_blank", "noopener");
    },
    "Export Python": () => pythonScript(p),
    "Save project": () => save(p),
    "Export PNG": exportPNG,
    Paste: paste,
    Undo: () => undo(),
    Redo: () => undo(true),
    "Focus canvas": () => expand((v) => !v),
    "Fit view": fitView,
    "Swap panels": () => {
      flip(!swap);
      localStorage.setItem("layout", swap ? "left" : "right");
    },
    "Shortcut settings": () => open("Shortcuts"),
    "Clear guides": () => edit((d) => delete d.guides),
    ...Object.fromEntries(
      Object.keys(tools).map((id) => [
        "Tool · " + title(id),
        () => {
          choose("domain");
          setTool(id as Tool);
        },
      ]),
    ),
    ...(ids.length
      ? {
          Copy: copySelection,
          Duplicate: duplicate,
          Delete: remove,
          "Create array": () => open("Array"),
          "Raise layer": () => changeOrder(1),
          "Lower layer": () => changeOrder(-1),
          "Group or ungroup": arrange,
        }
      : {}),
    ...(view === "result" ? { "Field explorer": () => open("Field explorer") } : {}),
  };
  const filtered = Object.keys(actions).filter((k) => k.toLowerCase().includes(query.toLowerCase()));
  function invoke(k: string) {
    popup(null);
    dropdown("");
    open("");
    actions[k]?.();
  }
  const menus: Record<string, string[]> = {
    File: ["Save project", "Export Python", "Export PNG", "Extrude in 3D"],
    Edit: [
      "Undo",
      "Redo",
      "Undo history",
      "Copy",
      "Paste",
      "Duplicate",
      "Delete",
      "Create array",
      "Group or ungroup",
      "Raise layer",
      "Lower layer",
      "Shortcut settings",
    ],
    View: ["Fit view", "Focus canvas", "Swap panels", "Clear guides", "Diagnostics", "Study runs", "Field explorer"],
  };
  useEffect(() => {
    if (!active) return;
    function close() {
      popup(null);
      dropdown("");
    }
    window.addEventListener("pointerdown", close);
    return () => window.removeEventListener("pointerdown", close);
  }, [active]);
  const current = result?.fields[field];
  const lastField = useRef<string | null>(null);
  useEffect(() => {
    if (current) lastField.current = current.name;
  }, [current]);
  const other =
    reference && current && p.w === reference.project.w && p.h === reference.project.h
      ? reference.data.fields.findIndex((f) => f.name === current.name && f.unit === current.unit)
      : -1;
  const compare = view === "result" && paired && other >= 0 && reference?.run !== runId;
  const previous = compare ? reference!.data.fields[other] : null;
  const low = current ? Math.min(Math.min(...current.values), previous ? Math.min(...previous.values) : Infinity) : 0;
  const high = current ? Math.max(Math.max(...current.values), previous ? Math.max(...previous.values) : -Infinity) : 1;
  const useLog = log && low >= 0 && high > low;
  const map =
    palette === "Auto" ? (current?.name === "Temperature" || current?.name === "Joule heating" ? "Thermal" : "Ocean") : palette;
  function exportPNG() {
    const canvases = Array.from(document.querySelectorAll<HTMLCanvasElement>(".workspace:not([hidden]) .viewport canvas"));
    const image = document.createElement("canvas");
    image.width = canvases.reduce((v, c) => v + c.width, 0);
    const header = Math.round(42 * devicePixelRatio);
    image.height = header + Math.max(...canvases.map((c) => c.height));
    const ctx = image.getContext("2d")!,
      style = getComputedStyle(document.documentElement);
    ctx.fillStyle = style.getPropertyValue("--area");
    ctx.fillRect(0, 0, image.width, image.height);
    ctx.fillStyle = style.getPropertyValue("--ink");
    ctx.font = 14 * devicePixelRatio + "px sans-serif";
    let x = 0;
    canvases.forEach((canvas, i) => {
      const name = i ? reference!.project.name : p.name;
      ctx.fillText(
        name +
          " · " +
          (current && view === "result" ? "Run " + (i ? reference!.run : runId) + " · " + current.name : title(view)),
        x + 14 * devicePixelRatio,
        header * 0.69,
        canvas.width - 28 * devicePixelRatio,
      );
      ctx.drawImage(canvas, x, header);
      x += canvas.width;
    });
    const link = document.createElement("a");
    link.download = p.name + "-" + view + ".png";
    link.href = image.toDataURL();
    link.click();
  }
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
    try {
      resolve(next);
    } catch (e) {
      message((e as Error).message);
      return;
    }
    if (next.items.length > 24) return message("Use up to 24 shapes.");
    if (record) {
      history.current.push(p);
      if (history.current.length > 80) history.current.shift();
      future.current = [];
    }
    cancel();
    inspect(-1);
    multi([]);
    measure(false);
    data(null);
    setScan(null);
    if (!reference || next.w !== p.w || next.h !== p.h) probe(null);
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
    update({ ...next, name: p.name }, "domain", false);
  }
  function remove() {
    if (!ids.length || locked) return;
    const next = structuredClone(p);
    for (const i of ids.slice().reverse()) {
      const [removed] = next.items.splice(i, 1);
      if (removed.op === "layer" && next.items[i]) next.items[i].op = "layer";
    }
    update(next, "domain");
  }
  function duplicate() {
    if (ids.length) {
      copySelection();
      paste();
    }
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
      const out = await run(p, action, job.signal, (stage) => {
        setProgress(stage);
        studies.log(stage);
      });
      if (job.signal.aborted) return;
      const dest = action === "solve" ? "result" : "mesh";
      if (action === "solve") {
        numberRun(studies.record(p, out));
        pair(true);
      }
      data(out);
      const retained = out.fields.findIndex((f) => f.name === lastField.current);
      setField(
        retained >= 0
          ? retained
          : p.physics.electric === "static"
            ? Math.max(
                0,
                out.fields.findIndex((f) => f.name === "Electric field"),
              )
            : 0,
      );
      if (!reference) probe(null);
      if (!pin && !reference) direction(out.fields[0]?.name === "Temperature");
      select(dest);
      show(dest);
      setTool("select");
      toggleLeft(true);
      fitView();
    } catch (e) {
      if (!job.signal.aborted) {
        message((e as Error).message);
        studies.log((e as Error).message);
        panel("Console");
      }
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
    if (typeof n !== "number" && n !== "domain") assigning(false);
    multi([]);
    measure(false);
    highlight(-1);
    message("");
    setTool("select");
    toggleLeft(true);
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
        (edge === "left") !== swap ? event.clientX : innerWidth - event.clientX,
        edge === "left" ? 265 : 285,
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
      if (mod && k === "k") {
        e.preventDefault();
        library();
        return;
      }
      if (mod && k === "c" && ids.length) {
        e.preventDefault();
        copySelection();
        return;
      }
      if (mod && k === "v") {
        e.preventDefault();
        paste();
        return;
      }
      if (!mod && keys[k] && actions[keys[k]]) {
        invoke(keys[k]);
        return;
      }
      if (k === "escape") {
        popup(null);
        dropdown("");
        measure(false);
      }
      if (!mod && k === "f") {
        e.shiftKey ? expand((v) => !v) : fitView();
        return;
      }
      if (k === "escape" && focus && !busy) {
        expand(false);
        return;
      }
      if (
        !mod &&
        view === "design" &&
        typeof node === "number" &&
        shape &&
        !locked &&
        tool === "select" &&
        ["arrowleft", "arrowright", "arrowup", "arrowdown"].includes(k)
      ) {
        e.preventDefault();
        const step = e.shiftKey ? 0.01 : 0.001;
        edit((d) => {
          for (const i of ids) {
            const s = d.items[i];
            s.x += step * (Number(k === "arrowright") - Number(k === "arrowleft"));
            s.y += step * (Number(k === "arrowup") - Number(k === "arrowdown"));
            tidyShape(d, s);
          }
        });
        return;
      }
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
        title={label}
        className={
          "tree-row " +
          (node === id || (typeof id === "number" && ids.includes(id)) ? "active " : "") +
          (typeof id === "number" ? "child" : "")
        }
        onContextMenu={(e) => {
          e.preventDefault();
          choose(id);
          popup([e.clientX, e.clientY]);
        }}
        onClick={(e) =>
          typeof id === "number"
            ? pick(
                p.items.flatMap((s, i) => (i === id || (s.group && s.group === p.items[id].group) ? [i] : [])),
                e.shiftKey,
              )
            : choose(id)
        }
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
  const welcome = !p.items.length && mode === "Geometry" && node === "domain" && tool === "select" && !measuring;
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
    <div
      hidden={!active}
      data-physics={physicsKind(p.physics)}
      className={"workspace work2 " + (swap ? "swapped " : "") + (!left || focus ? "left-off " : "")}
    >
      <div className="workflow">
        <button
          className="icon panel-toggle"
          title="Toggle model"
          onClick={() => {
            toggleLeft(focus || !left);
            expand(false);
          }}
        >
          <PanelLeft />
        </button>
        <div className="command-strip">
          <button title="Commands (⌘ K)" onClick={library}>
            <Command />
            Commands
          </button>
          <button title="Parameters" onClick={() => open("Parameters")}>
            <Braces />
            Parameters
          </button>
          <button title="Export Python" onClick={() => pythonScript(p)}>
            Python ↓
          </button>
        </div>
        <Modes mode={mode} go={go} busy={busy} />
        <div className="menu-strip">
          {Object.entries(menus).map(([name, items]) => (
            <div key={name} onPointerDown={(e) => e.stopPropagation()}>
              <button className={name === category ? "active" : ""} onClick={() => dropdown(category === name ? "" : name)}>
                {name}
              </button>
              {category === name && (
                <div className="menu">
                  {items.map((k) => (
                    <button key={k} disabled={!actions[k]} onClick={() => invoke(k)}>
                      {k}
                    </button>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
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
      </div>
      <main>
        <div className="model2 dock" key={mode}>
          <nav>
            <div className="dock-title">
              {mode}
              <small>{mode === "Geometry" || mode === "Materials" ? p.items.length + " regions" : ""}</small>
            </div>
            <div className="tree">
              {(mode === "Geometry" || mode === "Materials") && (
                <>
                  {row("domain", "Domain", <Box />, p.w + " × " + p.h + " µm")}
                  {p.items.map((s, i) => {
                    const Icon = tools[s.kind];
                    return (
                      <div key={i} className="layer-row">
                        {row(
                          i,
                          (s.group ? "↳ " : "") + s.name,
                          <Icon style={{ color: color(i) }} />,
                          s.op !== "layer" ? s.op : p.physics.optical ? (s.mat.tensor ? "εᵣ" : "n " + numeric(s.mat.n, 5)) : "",
                        )}
                        <button
                          title={s.hidden ? "Show in drawing" : "Hide in drawing · still solved"}
                          onClick={() => edit((d) => (d.items[i].hidden = !s.hidden))}
                        >
                          {s.hidden ? <EyeOff /> : <Eye />}
                        </button>
                        <button title={s.locked ? "Unlock" : "Lock"} onClick={() => edit((d) => (d.items[i].locked = !s.locked))}>
                          {s.locked ? <Lock /> : <Unlock />}
                        </button>
                      </div>
                    );
                  })}
                  {!p.items.length && <p className="empty">No regions yet</p>}
                </>
              )}
              {mode === "Physics" && (
                <>
                  {row("physics", "Equations", <Orbit />, activePhysics.join(" · "))}
                  {row("boundary", "Boundaries", <Scan />)}
                </>
              )}
              {mode === "Study" && (
                <>
                  {row("study", "Settings", <SlidersHorizontal />)}
                  {row("sweep", "Sweep", <ChartNoAxesCombined />, scan ? scan.rows.length + " samples" : "")}
                  <button className="tree-row" onClick={() => panel("Queue")}>
                    Study queue
                  </button>
                  <button className="tree-row" onClick={() => panel("Runs")}>
                    Saved solutions
                  </button>
                </>
              )}
            </div>
            {reference && mode !== "Results" && (
              <div className="stored">
                <Camera />
                Run {reference.run} kept
                <button title="Clear stored run" onClick={() => keep(null)}>
                  ×
                </button>
              </div>
            )}
          </nav>
          <aside>
            {(mode === "Geometry" || mode === "Materials") && <div className="dock-title">{heading}</div>}
            {node === "result" && result && current ? (
              <Results
                current={{ project: p, data: result, run: runId }}
                reference={reference}
                store={(r) => {
                  keep(r);
                  pair(true);
                }}
                compare={compare}
                toggle={pair}
                field={field}
                other={other}
                point={point}
                probe={probe}
              />
            ) : node === "sweep" ? (
              <Sweep
                project={p}
                busy={busy}
                execute={(key, start, end, count) => calculate("solve", { key, start, end, count })}
                scan={scan}
              />
            ) : (
              <>
                {node === "mesh" && result && cell >= 0 && result.cells[cell] && (
                  <section className="group">
                    Triangle {cell}
                    <p>
                      Quality {result.quality[cell].toFixed(5)} · {p.items[result.labels[cell] - 1]?.name ?? "Background"}
                    </p>
                  </section>
                )}
                {typeof node === "number" && p.items[node].bind && (
                  <button onClick={() => open("Parameters")}>Edit bound dimensions</button>
                )}
                {node === "boundary" && edge >= 0 && (
                  <div className="edge-label">{faces[edge]} edge · select another on the canvas</div>
                )}
                <fieldset disabled={locked} className="inspector">
                  {mode === "Materials" && (
                    <button onClick={materials}>
                      <Paint />
                      Browse material library
                    </button>
                  )}
                  <Properties
                    materialsOnly={mode === "Materials"}
                    edge={edge}
                    key={node}
                    node={node}
                    p={p}
                    edit={edit}
                    duplicate={duplicate}
                    remove={remove}
                    mesh={() => calculate("mesh")}
                    result={result}
                  />
                </fieldset>
              </>
            )}
          </aside>
        </div>
        <div className="splitter" onPointerDown={(e) => resize(e, "left")} />
        <div className="stage">
          <div className="tools" role="group" aria-label="Canvas tools">
            {view === "design" && mode !== "Geometry" ? (
              <>
                <span>
                  {mode === "Materials"
                    ? "Select regions to assign a material"
                    : node === "boundary"
                      ? "Select an edge to set its condition"
                      : heading}
                </span>
              </>
            ) : view === "design" ? (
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
                        measure(false);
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
                  <select
                    className="palette"
                    aria-label="Color map"
                    value={palette}
                    onChange={(e) => recolor(e.target.value as Palette | "Auto")}
                  >
                    {["Auto", ...Object.keys(palettes)].map((k) => (
                      <option key={k}>{k}</option>
                    ))}
                  </select>
                  <button
                    disabled={low < 0 || low === high}
                    aria-pressed={useLog}
                    title="Logarithmic color scale · six decades"
                    onClick={() => setLog(!log)}
                  >
                    Log
                  </button>
                  <button title="Show material interfaces" aria-pressed={outlines} onClick={() => outline(!outlines)}>
                    <ScanLine />
                  </button>
                  <button className="active" onClick={() => open("Field explorer")}>
                    <FlaskConical />
                    Explore
                  </button>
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
          {mode === "Geometry" && ids.length > 0 && (
            <div className="context-tools">
              <small>{ids.length} selected</small>
              <button onClick={materials}>Material library</button>
              <button title="Copy" onClick={copySelection}>
                <Copy />
              </button>
              <button title="Paste" onClick={paste}>
                <ClipboardPaste />
              </button>
              <button disabled={locked} onClick={() => open("Array")}>
                Array
              </button>
              <button title="Group or ungroup" disabled={locked} onClick={arrange}>
                <Bundle />
                Group
              </button>
              {ids.length > 1 && (
                <select
                  aria-label="Align selection"
                  disabled={locked}
                  value=""
                  onChange={(event) => {
                    const [axis, side] = event.target.value.split(":") as ["x" | "y", string];
                    const size = axis === "x" ? "w" : "h";
                    if (ids.some((i) => p.items[i].bind?.[axis])) return message("Clear the position binding before aligning.");
                    const left = Math.min(...ids.map((i) => p.items[i][axis] - p.items[i][size] / 2));
                    const right = Math.max(...ids.map((i) => p.items[i][axis] + p.items[i][size] / 2));
                    edit((d) => {
                      for (const i of ids) {
                        const s = d.items[i];
                        s[axis] = side === "min" ? left + s[size] / 2 : side === "max" ? right - s[size] / 2 : (left + right) / 2;
                      }
                    });
                    multi(extra);
                  }}
                >
                  <option value="" disabled>
                    Align
                  </option>
                  <option value="x:min">Left</option>
                  <option value="x:center">Center x</option>
                  <option value="x:max">Right</option>
                  <option value="y:min">Bottom</option>
                  <option value="y:center">Center y</option>
                  <option value="y:max">Top</option>
                </select>
              )}
              <button disabled={locked} title="Raise layer" onClick={() => changeOrder(1)}>
                <ArrowUp />
              </button>
              <button disabled={locked} title="Lower layer" onClick={() => changeOrder(-1)}>
                <ArrowDown />
              </button>
              {typeof node === "number" && node > 0 && (
                <select
                  disabled={locked}
                  aria-label="Boolean operation"
                  value={p.items[node].op}
                  onChange={(e) => edit((d) => (d.items[node].op = e.target.value as Shape["op"]))}
                >
                  <option value="layer">Layer</option>
                  <option value="union">Union</option>
                  <option value="subtract">Subtract</option>
                  <option value="intersect">Intersect</option>
                </select>
              )}
            </div>
          )}
          <div className={"plots " + (compare ? "paired" : "")}>
            {(compare ? [false, true] : [false]).map((ref) => (
              <div key={String(ref)} className="viewport">
                {view === "result" && (
                  <div className="run-label">
                    {ref ? "Reference" : "Run"} {ref ? reference!.run : runId}{" "}
                    {compare && " · " + (ref ? reference!.project.name : p.name)}
                  </div>
                )}
                <Drawing
                  ids={ids}
                  pick={pick}
                  face={edge}
                  edge={(i) => {
                    choose("boundary");
                    highlight(i);
                  }}
                  inspect={(i) => {
                    inspect(i);
                    toggleLeft(true);
                  }}
                  menu={(x, y) => popup([x, y])}
                  measure={measuring}
                  distance={read}
                  editDimension={(k) => {
                    if (typeof node !== "number") return;
                    const el = document.querySelector<HTMLInputElement>(
                      '.workspace:not([hidden]) aside input[aria-label="' +
                        (p.items[node].kind === "circle" ? "Diameter" : k === "w" ? "Width" : "Height") +
                        '"]',
                    );
                    el?.focus();
                    el?.select();
                  }}
                  key={fit}
                  active={active}
                  project={ref ? reference!.project : p}
                  selected={node}
                  view={view}
                  tool={tool}
                  snap={snap}
                  light={light}
                  zoom={zoom}
                  fieldIndex={ref ? other : field}
                  data={ref ? reference!.data : result}
                  reference={ref}
                  palette={map}
                  low={low}
                  high={high}
                  log={useLog}
                  grid={grid}
                  labels={labels}
                  outlines={outlines}
                  zoomTo={zoomTo}
                  paired={compare}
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
            ))}
          </div>
          {view === "result" && result && current && (
            <Profile
              data={result}
              project={p}
              field={field}
              reference={compare ? reference : null}
              other={other}
              point={point}
              probe={probe}
              vertical={vertical}
              direction={direction}
              pin={pin}
              setPin={setPin}
            />
          )}
          <div className="under">
            <button aria-label="Undo" disabled={!history.current.length} onClick={() => undo()}>
              <Undo2 />
            </button>
            <button aria-label="Redo" disabled={!future.current.length} onClick={() => undo(true)}>
              <Redo2 />
            </button>
            {view === "design" && (
              <>
                <button title="Toggle grid" aria-pressed={grid} onClick={() => showGrid(!grid)}>
                  <Grid3x3 />
                </button>
                <button title="Toggle region labels" aria-pressed={labels} onClick={() => label(!labels)}>
                  <Tags />
                </button>
              </>
            )}
            {view === "design" && (
              <>
                <button
                  title="Measure distance"
                  aria-pressed={measuring}
                  onClick={() => {
                    measure(!measuring);
                    setTool("select");
                    read("");
                  }}
                >
                  <Ruler />
                  {measuring ? distance : ""}
                </button>
                <button
                  title="Add construction guides"
                  onClick={() => {
                    const input = prompt("Guide intersection x, y (µm)", "0, 0");
                    if (!input) return;
                    const xy = input.split(",").map(Number);
                    if (xy.length === 2 && xy.every(Number.isFinite) && (p.guides?.length ?? 0) < 50)
                      edit((d) => (d.guides = [...(d.guides ?? []), xy as Point]));
                    else message("Enter two coordinates. Up to 50 guide pairs.");
                  }}
                >
                  + Guides
                </button>
              </>
            )}
            <button title="Export PNG" onClick={exportPNG}>
              <ImageDown />
              PNG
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
            <button title="Focus canvas (Shift + F)" aria-pressed={focus} onClick={() => expand(!focus)}>
              <Focus />
            </button>
            <button onClick={fitView} title="Reset view">
              <Maximize />
            </button>
          </div>
        </div>
      </main>
      {!focus && (
        <Dock
          tab={tab}
          open={panel}
          p={p}
          data={result}
          studies={studies}
          progress={progress}
          restore={restore}
          reference={(r) => {
            keep(r);
            pair(true);
            panel("");
          }}
          undo={history.current}
          rewind={(i) => update(structuredClone(history.current[i]), "domain")}
        />
      )}
      {menu && (
        <div
          className="menu"
          style={{ left: clamp(menu[0], 4, innerWidth - 205), top: clamp(menu[1], 4, innerHeight - 304) }}
          onPointerDown={(e) => e.stopPropagation()}
        >
          {["Copy", "Paste", "Duplicate", "Create array", "Materials", "Parameters", "Delete", "Fit view", "Diagnostics"]
            .filter((k) => actions[k])
            .map((k) => (
              <button key={k} onClick={() => invoke(k)}>
                {k}
              </button>
            ))}
        </div>
      )}
      {dialog && (
        <Modal heading={dialog} close={() => open("")}>
          {dialog === "Commands" && (
            <div className="commands">
              <input
                autoFocus
                aria-label="Find command"
                placeholder="Find a command…"
                value={query}
                onChange={(e) => search(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && filtered.length) invoke(filtered[0]);
                }}
              />
              {filtered.map((k) => (
                <button key={k} onClick={() => invoke(k)}>
                  {k}
                </button>
              ))}
            </div>
          )}
          {dialog === "Shortcuts" && (
            <div className="commands">
              <p>Assign a single letter or digit to override a shortcut.</p>
              {Object.keys(actions).map((k) => (
                <label key={k}>
                  {k}
                  <input
                    maxLength={1}
                    value={Object.keys(keys).find((key) => keys[key] === k) ?? ""}
                    onChange={(e) => {
                      const n = Object.fromEntries(Object.entries(keys).filter(([, v]) => v !== k));
                      if (e.target.value) n[e.target.value.toLowerCase()] = k;
                      assign(n);
                      localStorage.setItem("custom-keys", JSON.stringify(n));
                    }}
                  />
                </label>
              ))}
            </div>
          )}
          {dialog === "Parameters" && (
            <Parameters
              p={p}
              apply={(next) => {
                update(next);
                open("");
              }}
            />
          )}
          {dialog === "Materials" && (
            <Materials
              p={p}
              targets={ids.length ? ids : [-1]}
              apply={(m) => {
                edit((d) => {
                  if (ids.length) ids.forEach((i) => (d.items[i].mat = structuredClone(m)));
                  else d.bg = m;
                });
                open("");
              }}
            />
          )}
          {dialog === "Array" && ids.length > 0 && (
            <ArrayTool
              p={p}
              ids={ids}
              apply={(next) => {
                update(next);
                open("");
              }}
            />
          )}
          {dialog === "Field explorer" && result && current && (
            <Lab p={p} data={result} field={field} refRun={reference} other={other} light={light} map={map} />
          )}
        </Modal>
      )}
      <footer>
        <span id={active ? "state" : undefined}>
          {progress || (result?.fields.length ? "Solved" : result ? "Mesh ready" : "Ready")}
        </span>
        <span className="hint">
          {mode === "Materials"
            ? "Shift-click to assign a material to multiple regions"
            : mode === "Physics"
              ? "Choose equations and boundary conditions"
              : mode === "Study"
                ? "Configure a single solve or parameter sweep"
                : hint}
        </span>
        <div className="grow" />
        {result && (
          <small>
            {result.cells.length.toLocaleString()} triangles {result.seconds ? " · " + result.seconds.toFixed(2) + " s" : ""}
          </small>
        )}
        <PhysicsMark kind={physicsKind(p.physics)} label />
      </footer>
      {error && (
        <button className="alert" role="alert" onClick={() => message("")}>
          {error} ×
        </button>
      )}
    </div>
  );
}
