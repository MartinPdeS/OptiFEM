import { Modes, Mode, modes, PhysicsMark } from "./modes";
import { Cad, Tool } from "./cad";
import { Issue, Run, contacts, boundary, prepare, validate, difference, meshLimit, meshCandidates } from "./project3";
import {
  ProbeInput,
  Convergence,
  Integrals,
  Materials3,
  Assignment,
  Boundaries,
  Sizing,
  Study3,
  ResourcePanel,
  Profile,
  Series,
  variants,
  parameters,
} from "./panels3";
import { Contact } from "./solid";
import {
  SlidersHorizontal,
  X,
  Eye,
  EyeOff,
  Plus,
  Redo2,
  MousePointer2,
  Move3d,
  Scaling,
  RotateCw,
  Magnet,
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  Command,
} from "lucide-react";
import { useEffect, useRef, useState, useMemo } from "react";
import {
  Box,
  Download,
  FolderOpen,
  Library,
  Play,
  Square,
  Trash2,
  ArrowUp,
  ArrowDown,
  Sun,
  Moon,
  Copy,
  Undo2,
  House,
  Grid3X3,
  Scan,
  Maximize2,
  Minimize2,
  Camera,
  Orbit,
  Waypoints,
  CircleDot,
  Cylinder,
  Triangle,
  PanelLeft,
} from "lucide-react";
import { Chart } from "./presets";
import { Gallery } from "./gallery";
import { NumberBox, Choice, Group, FieldSummary, Modal } from "./controls";
import { color, download, numeric, parse } from "./model";
import { Vec, Volume, Body, body, examples, volumeCatalog, preset, physics, VolumeResult, parseVolume, extrude } from "./solid";
import { displayField } from "./tetra";
import { interpolate, roundLayers } from "./surfaces";
import { views, volumeFigure } from "./volumeView";
import { runJob } from "./solver";
import "./volume.css";

const axes = ["x", "y", "z"];
const kinds = { box: "Box", cylinder: "Cylinder", sphere: "Sphere", extrusion: "Extrusion" };
export function VolumeStudio() {
  const [draft, set] = useState<Volume>(() =>
    prepare(
      (() => {
        try {
          const key = new URLSearchParams(location.search).get("extrude");
          if (key && /^[a-f0-9-]+$/.test(key)) {
            const value = localStorage.getItem("extrude-" + key);
            if (value) {
              localStorage.removeItem("extrude-" + key);
              return extrude(parse(JSON.parse(value)));
            }
          }
          const saved = sessionStorage.getItem("volume");
          if (saved) return parseVolume(JSON.parse(saved));
        } catch {}
        return preset(examples[0]);
      })(),
    ),
  );
  const [selected, select] = useState(-1),
    [mesh, setResult] = useState<VolumeResult | null>(null),
    [error, fail] = useState(""),
    [stage, status] = useState(""),
    [view, show] = useState("Solids"),
    [fieldIndex, pick] = useState(0),
    [axis, orient] = useState(2),
    [position, move] = useState(0.5),
    [level, threshold] = useState(0.45),
    [light, theme] = useState(localStorage.getItem("theme") === "light");
  const [probes, setProbes] = useState<Vec[]>([]);
  function inspect(point: Vec | null) {
    setProbes((old) => (point ? [...old, point].slice(-12) : []));
  }
  const [mode, workspace] = useState<Mode>("Geometry");
  const [tool, changeTool] = useState<Tool>("select");
  const [hidden, hide] = useState<number[]>([]);
  const [snap, snapping] = useState(false);
  const [adding, addMenu] = useState(false);
  const [multi, second] = useState(-1);
  const [context, menu] = useState<[number, number] | null>(null);
  const [library, browse] = useState(false);
  const [keymap, commands] = useState(false);
  const [contact, chooseContact] = useState<Contact>("sink");
  const [configs, saveConfigs] = useState<{ name: string; project: Volume; study: Series }[]>([]);
  const [configName, titleConfig] = useState("");
  const [scope, setScope] = useState(-1),
    [single, toggle] = useState(false);
  const [runs, store] = useState<Run[]>([]),
    [runId, setRunId] = useState(0),
    [refId, compareTo] = useState(0);
  const serial = useRef(0);
  const [study, setStudy] = useState<Series>({ kind: "single", key: "", start: 0, end: 1, count: 4 });
  const [report, summary] = useState<string[]>([]);
  const [meshView, setMeshView] = useState("Full mesh");
  const [quality, qualityMode] = useState("wire");
  const [panelWidth, width] = useState(306);
  const [manual, range] = useState(false),
    [low, lower] = useState(0),
    [high, upper] = useState(1);
  const [pair, paired] = useState(false);
  const [log, logarithm] = useState(false);
  const run = mode === "Results" ? (runs.find((r) => r.id === runId) ?? runs[0]) : undefined;
  const reference = runs.find((r) => r.id === refId);
  const p = run?.project ?? draft;
  const result = run?.data ?? mesh;
  const issues = validate(draft, mesh);
  const warning = error || (mode !== "Results" && !stage && mesh?.resources?.warning) || "";

  const cad = mode !== "Results" && mode !== "Mesh";
  const activeContact = contacts(p).includes(contact) ? contact : (contacts(p)[0] ?? "terminal");
  const stale = run && JSON.stringify(run.project) !== JSON.stringify(draft);
  const future = useRef<Volume[]>([]);
  const [options, configure] = useState({
    overlay: false,
    cross: false,
    arrows: 0,
    grid: true,
    frame: false,
    paths: true,
    local: true,
    camera: "iso",
    palette: "Viridis",
    revision: 0,
  });
  const [left, toggleLeft] = useState(true);
  const expanded = !left;
  const [solving, setSolving] = useState(false);
  const preview = useRef<number | undefined>(undefined);
  const history = useRef<Volume[]>([]),
    active = useRef<AbortController | null>(null),
    input = useRef<HTMLInputElement>(null);
  const rawField = run?.data.fields[fieldIndex];
  const delta = useMemo(
    () => (run && reference && rawField ? difference(run, reference, rawField) : undefined),
    [run, reference, rawField],
  );
  const [sampling, setSampling] = useState("quadratic");
  const supportsSampling = view === "Slice" || view === "Clip" || view === "Surface";
  const quadratic = view === "Slice" && !!rawField?.quadratic;
  const method = !supportsSampling ? "nodal" : sampling === "quadratic" && !quadratic ? "material" : sampling;
  const source = pair ? rawField : (delta ?? rawField);
  const field = useMemo(() => (run && source ? displayField(run.data, source, method) : undefined), [run, source, method]);
  const companion = useMemo(() => {
    if (!pair || !reference || !delta) return;
    const other = reference.data.fields.find((f) => f.name === field?.name && f.unit === field?.unit);
    return other ? displayField(reference.data, other, method) : undefined;
  }, [pair, reference, delta, field, method]);
  const extent = useMemo(() => {
    if (manual && high > low) return [low, high];
    if (!companion || !field) return;
    return [Math.min(field.limits[0], companion.limits[0]), Math.max(field.limits[1], companion.limits[1])];
  }, [manual, high, low, field, companion]);
  const balance = result?.ports
    ? Object.values(result.ports)
        .flat()
        .reduce((sum, v) => sum + v * v, 0)
    : 0;
  const current = p.items[selected];
  const viewing = !!field && view !== "Solids" && view !== "Mesh";
  const curved = roundLayers(p);
  const surface = curved.length > 0;
  const flow = result?.fields.find((f) => f.vectors);
  const [min, max] = field?.limits ?? [0, 0];
  const signed = min < 0 && max > 0;
  const cameraButtons = ["iso", "x", "y", "z"];
  const webgl = useMemo(() => !!document.createElement("canvas").getContext("webgl2"), []);
  const scattering = p.physics === "scattering",
    wave = p.physics === "wave",
    heat = p.physics === "heat" || p.physics === "joule",
    electric = p.physics !== "heat" && !wave && !scattering;
  const canvas = useRef<HTMLDivElement>(null);
  const [compact, resize] = useState(window.innerWidth <= 800);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => resize(entry.contentRect.width < 570));
    observer.observe(canvas.current!);
    return () => observer.disconnect();
  }, []);
  const figure = useMemo(
    () =>
      !cad && result && (mode === "Mesh" || field)
        ? volumeFigure(
            p,
            result,
            view,
            field,
            axis,
            position,
            level,
            light,
            selected,
            compact || !!companion,
            { ...options, meshView, quality, range: extent, paths: options.paths && (!delta || pair), log: log && !signed },
            probes,
          )
        : null,
    [
      p,
      result,
      view,
      field,
      axis,
      position,
      level,
      light,
      selected,
      compact,
      options,
      probes,
      quality,
      meshView,
      extent,
      delta,
      pair,
      cad,
      log,
      signed,
    ],
  );
  const otherPlot = useMemo(
    () =>
      companion && reference
        ? volumeFigure(
            reference.project,
            reference.data,
            view,
            companion,
            axis,
            position,
            level,
            light,
            -1,
            true,
            { ...options, quality, range: extent, log: log && !signed },
            probes,
          )
        : null,
    [companion, reference, view, axis, position, level, light, options, quality, extent, log, signed, probes],
  );
  useEffect(() => {
    document.documentElement.classList.toggle("light", light);
  }, [light]);
  function replace(next: Volume, id = selected, record = true, fitted?: VolumeResult) {
    const ready = prepare(next);
    if (new Blob([JSON.stringify(ready)]).size > 130000) {
      fail("Too many faces. Select a smaller patch or use a domain plane.");
      return;
    }
    if (record) {
      future.current = [];
      history.current.push(draft);
      if (history.current.length > 60) history.current.shift();
    }
    active.current?.abort();
    setResult(fitted ?? null);
    inspect(null);
    second(-1);
    set(ready);
    if (mode === "Results") workspace("Geometry");
    if (!next.items.length && meshView === "Solids") setMeshView("Full mesh");
    if (next.items.length !== draft.items.length) {
      hide([]);
      changeTool("select");
      setScope(-1);
    }
    if (
      next.physics !== draft.physics ||
      next.items.length !== draft.items.length ||
      !Object.hasOwn(parameters(ready), study.key)
    )
      setStudy({ ...study, kind: "single", key: "" });
    select(id);
    pick(0);
    show(view === "Mesh" ? "Mesh" : "Solids");
    fail("");
  }
  function edit(change: (draft: Volume) => void, id = selected) {
    const next = structuredClone(draft);
    change(next);
    replace(next, id);
  }
  function choose(i: number) {
    second(-1);
    select(i);
    changeTool("select");
    toggleLeft(true);
  }
  function go(m: Mode) {
    second(-1);
    workspace(m);
    toggleLeft(true);
    menu(null);
    changeTool("select");
    inspect(null);
    if (m === "Materials" && draft.items[selected]?.op !== "layer") select(-1);
    if (m === "Physics" && scope > draft.items.filter((s) => s.op === "layer").length) setScope(-1);
    if (m === "Results") {
      show("Slice");
      pick(0);
      range(false);
      logarithm(false);
    } else show(m === "Mesh" ? "Mesh" : "Solids");
  }
  function load(next: Volume) {
    replace(next, -1);
    setMeshView("Full mesh");
    go("Geometry");
    setStudy({ ...study, kind: "single", key: "" });
    saveConfigs([]);
    titleConfig("");
    store([]);
    summary([]);
    compareTo(0);
    hide([]);
    setScope(-1);
    configure({ ...options, camera: "iso", revision: options.revision + 1 });
  }
  function undo(redo: boolean) {
    const next = (redo ? future : history).current.pop();
    if (next) {
      (redo ? history : future).current.push(draft);
      replace(next, -1, false);
      go("Geometry");
    }
  }
  function create(kind: Body["kind"]) {
    if (draft.items.length >= 24) {
      fail("Use up to 24 solids.");
      return;
    }
    go("Geometry");
    addMenu(false);
    const length = Math.min(...draft.size) * 0.55;
    const solid = body(kind, [length, length, length]);
    solid.name += " " + (draft.items.length + 1);
    if (draft.physics === "heat" || draft.physics === "joule") solid.mat.q = 1e14;
    edit((d) => d.items.push(solid), draft.items.length);
  }
  function duplicate() {
    if (!current || p.items.length >= 24) return;
    const copy = structuredClone(current);
    copy.name += " copy";
    copy.op = "layer";
    const k = p.size.findIndex((v, i) => v > current.size[i] * 1.25);
    if (k >= 0) copy.center[k] = (current.center[k] > 0 ? -1 : 1) * (p.size[k] - current.size[k]) * 0.45;
    edit((d) => d.items.push(copy), p.items.length);
  }
  function remove() {
    if (!current) return;
    edit((d) => {
      d.items.splice(selected, 1);
      if (current.op === "layer" && d.items[selected]) d.items[selected].op = "layer";
    }, -1);
  }
  function mark(value: string | Vec[], append: boolean) {
    if (!mesh && typeof value !== "string") return;
    edit((d) => {
      const previous = boundary(d, activeContact);
      if (typeof value === "string") {
        (d.contacts ??= {})[activeContact] = value;
        if (activeContact !== "sink" && typeof boundary(d, activeContact === "terminal" ? "ground" : "terminal") === "string") {
          d.electrodes = value[0];
          d.contacts[activeContact === "terminal" ? "ground" : "terminal"] = value[0] + (value.endsWith("min") ? "_max" : "_min");
        }
      } else {
        const faces = new Map<string, Vec>();
        if (append && typeof previous !== "string" && previous.meshId === mesh!.meshId)
          for (const f of previous.faces) faces.set(f.join(), f);
        for (const f of value) if (!faces.delete(f.join())) faces.set(f.join(), f);
        if (faces.size) (d.contacts ??= {})[activeContact] = { meshId: mesh!.meshId, faces: [...faces.values()] };
        else if (d.contacts) delete d.contacts[activeContact];
      }
    });
  }
  function jump(issue: Issue) {
    go(issue.mode);
    if (issue.item !== undefined) choose(issue.item);
  }
  function displayRun(out: Run) {
    fail("");
    setRunId(out.id);
    compareTo(0);
    pick(0);
    inspect(null);
    workspace("Results");
    toggleLeft(true);
    range(false);
    logarithm(false);
    show(roundLayers(out.project).length && out.project.physics === "static" ? "Surface" : "Slice");
    if (out.project.physics === "scattering") {
      const [azimuth, elevation] = (out.project.angles ?? [0, 0, 0]).map((v) => (v * Math.PI) / 180);
      const normal = Math.abs(Math.sin(elevation)) < 0.5 ? 2 : Math.abs(Math.cos(azimuth)) > Math.abs(Math.sin(azimuth)) ? 1 : 0;
      orient(normal);
      configure((old) => ({ ...old, camera: ["x", "y", "z"][normal], revision: old.revision + 1 }));
    } else orient(out.project.physics === "wave" ? 1 : 2);
    move(0.5);
  }
  async function calculate(solve: boolean, batch = false, fit = false) {
    if (solve && (issues.length || mesh?.resources?.warning || meshLimit(error))) {
      go("Study");
      return;
    }
    active.current?.abort();
    window.clearTimeout(preview.current);
    setSolving(solve);
    const controller = new AbortController();
    active.current = controller;
    fail("");
    try {
      if (fit) {
        status("Fitting mesh");
        for (const candidate of meshCandidates(draft)) {
          let fitted: VolumeResult;
          try {
            fitted = await runJob<VolumeResult>(candidate, "mesh", controller.signal, () => {});
          } catch (reason) {
            if (meshLimit((reason as Error).message)) continue;
            throw reason;
          }
          if (controller.signal.aborted) return;
          if (fitted.resources?.warning) continue;
          replace(candidate, selected, true, fitted);
          go("Mesh");
          return;
        }
        throw Error("No mesh fit the budget. Adjust intervals or simplify geometry.");
      }
      const inputs = batch ? variants(draft, study) : [draft];
      if (batch && study.kind === "convergence" && new Set(inputs.map((model) => model.grid.join())).size < inputs.length)
        throw Error("Increase base intervals for three distinct meshes.");
      if (batch && study.kind === "sensitivity" && study.start === study.end) throw Error("Choose distinct endpoints.");
      const results: Run[] = [];
      for (const model of inputs) {
        const prefix = inputs.length > 1 ? results.length + 1 + "/" + inputs.length + " · " : "";
        if (solve && validate(model).length) throw Error(prefix + validate(model)[0].message);
        status(prefix + (solve ? "Solving" : "Meshing"));
        const data = await runJob<VolumeResult>(model, solve ? "solve" : "mesh", controller.signal, (msg) =>
          status(prefix + msg),
        );
        if (controller.signal.aborted) return;
        if (!solve) {
          setResult(data);
          return;
        }
        const out = { id: ++serial.current, project: model, data, time: new Date().toLocaleTimeString() };
        results.push(out);
        store((prev) => [out, ...prev].slice(0, 8));
        if (model === draft) setResult(data);
      }
      const first = results[0],
        last = results.at(-1)!;
      const metric = (run: Run) => run.data.metrics[0]?.[1] ?? Math.max(...run.data.fields[0].values);
      const report =
        inputs.length > 1 && study.kind !== "convergence"
          ? [
              first.data.metrics[0]?.[0] ?? "Peak " + first.data.fields[0].name,
              ...results.map((o) => {
                const v = study.kind === "pml" ? o.project.pml + " layers" : parameters(o.project)[study.key].join(" ");
                return "#" + o.id + " · " + v + " → " + numeric(metric(o), 6);
              }),
            ]
          : [];
      if (results.length > 1 && study.kind === "sensitivity")
        report.push(
          "Slope per " +
            parameters(draft)[study.key][1] +
            " · " +
            numeric((metric(last) - metric(first)) / (study.end - study.start), 6),
        );
      if (batch && study.kind === "convergence") setResult(last.data);
      summary(report);
      displayRun(last);
    } catch (e) {
      if (!controller.signal.aborted) fail((e as Error).message);
    } finally {
      if (controller === active.current) {
        status("");
        setSolving(false);
        active.current = null;
      }
    }
  }
  useEffect(() => {
    try {
      sessionStorage.setItem("volume", JSON.stringify(draft));
    } catch {
      fail("Session storage unavailable. Save your project to a file.");
    }
    if (!mesh) preview.current = window.setTimeout(() => calculate(false), 300);
    return () => {
      window.clearTimeout(preview.current);
      active.current?.abort();
    };
  }, [draft]);
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (library) return;
      if (e.key === "Escape") {
        commands(false);
        addMenu(false);
        menu(null);
        changeTool("select");
      }
      if ((e.target as HTMLElement)?.matches("input,textarea,select") || solving) return;
      const control = e.ctrlKey || e.metaKey,
        k = e.key.toLowerCase();
      if (control && k === "k") {
        e.preventDefault();
        commands(true);
      }
      if (control && k === "z") {
        e.preventDefault();
        undo(e.shiftKey);
      }
      if (mode !== "Geometry") return;
      if (control && k === "d") {
        e.preventDefault();
        duplicate();
      }
      if (k === "delete" || k === "backspace") {
        e.preventDefault();
        remove();
      }
      if (!control && current && ["g", "s", "r"].includes(k) && (k !== "r" || ["box", "extrusion"].includes(current.kind)))
        changeTool(k === "g" ? "translate" : k === "s" ? "scale" : "rotate");
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });

  const sample = Math.round(position * 1000);
  const count = p.grid[0] * p.grid[1] * (p.grid[2] + (wave ? p.pml : 0));
  const unsupported = wave && Math.max(p.size[0], p.size[1]) * p.bg.n >= p.wavelength / 2;
  return (
    <div
      data-physics={p.physics}
      className={"vol work3" + (left ? "" : " no-model")}
      style={{ "--panel3": panelWidth + "px" } as React.CSSProperties}
      onPointerDown={() => {
        menu(null);
        addMenu(false);
      }}
    >
      <header className="bar">
        <img src={"/assets/logo-" + (light ? "light" : "dark") + ".svg"} alt="OptiFEM" />
        <button title="Workspace home" onClick={() => location.assign("/")}>
          <House />
        </button>
        <b>3D Studio</b>
        <PhysicsMark kind={p.physics} />
        <input
          aria-label="Volume name"
          maxLength={70}
          key={draft.name}
          defaultValue={draft.name}
          onBlur={(e) => {
            if (e.target.value.trim() && e.target.value !== draft.name) replace({ ...draft, name: e.target.value });
          }}
        />
        <button title="Examples" aria-haspopup="dialog" disabled={solving} onClick={() => browse(true)}>
          <Library /> Examples
        </button>
        <button title="Open 3D project or extrude drawing" onClick={() => input.current?.click()}>
          <FolderOpen />
          Open
        </button>
        <input
          ref={input}
          hidden
          type="file"
          accept=".json"
          onChange={async (e) => {
            const file = e.target.files?.[0];
            e.target.value = "";
            if (!file) return;
            try {
              if (file.size > 131072) throw Error("Project exceeds 128 KiB.");
              const raw = JSON.parse(await file.text());
              load(raw.format === 2 ? extrude(parse(raw)) : parseVolume(raw));
            } catch (e) {
              fail(
                e instanceof Error && e.message.startsWith("Extrusion")
                  ? e.message
                  : "Choose a valid 2D or 3D Studio JSON drawing.",
              );
            }
          }}
        />
        <button title="Save 3D project" onClick={() => download(JSON.stringify(draft), draft.name + ".json")}>
          <Download />
          Save
        </button>
        <button title="Undo" disabled={!history.current.length} onClick={() => undo(false)}>
          <Undo2 />
        </button>
        <button title="Redo" disabled={!future.current.length} onClick={() => undo(true)}>
          <Redo2 />
        </button>
        <span className="grow" />
        <button title="Commands (⌘ K)" onClick={() => commands(true)}>
          <Command />
        </button>
        <button title="Model panel" aria-pressed={left} onClick={() => toggleLeft(!left)}>
          <PanelLeft />
        </button>
        <button title="Switch theme" onClick={() => theme(!light)}>
          {light ? <Moon /> : <Sun />}
        </button>
        {solving ? (
          <button onClick={() => active.current?.abort()}>
            <Square />
            Stop
          </button>
        ) : (
          <button className="primary" onClick={() => calculate(true, mode === "Study")}>
            <Play />
            {mode === "Study" && study.kind !== "single" ? "Run study" : "Solve"}
          </button>
        )}
      </header>
      <Modes mode={mode} go={go} busy={solving} />
      <section className="v-layout">
        <aside className="v-left" key={mode}>
          <div className="title3">
            <strong>{mode}</strong>
            {mode === "Geometry" && (
              <div onPointerDown={(e) => e.stopPropagation()}>
                <button className="add3" aria-expanded={adding} onClick={() => addMenu(!adding)}>
                  <Plus />
                  Add
                  <ChevronDown />
                </button>
                {adding && (
                  <div className="addlist3">
                    {Object.entries(kinds).map(([k, name], i) => {
                      const Icon = [Box, Cylinder, CircleDot, Triangle][i];
                      return (
                        <button key={k} onClick={() => create(k as Body["kind"])}>
                          <Icon />
                          {name}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>
          {mode === "Geometry" && (
            <>
              <div className="tree3">
                <button aria-pressed={selected < 0} onClick={() => choose(-1)}>
                  <Box />
                  Domain<small>{p.size.join(" × ")} µm</small>
                </button>
                {p.items.map((s, i) => {
                  const Icon =
                    s.kind === "box" ? Box : s.kind === "sphere" ? CircleDot : s.kind === "cylinder" ? Cylinder : Triangle;
                  return (
                    <div
                      key={i}
                      className={s.op === "layer" ? "" : "operand3"}
                      onContextMenu={(e) => {
                        e.preventDefault();
                        choose(i);
                        menu([e.clientX, Math.min(innerHeight - 180, e.clientY)]);
                      }}
                    >
                      <button
                        aria-pressed={selected === i || multi === i}
                        onClick={(e) => {
                          if (e.shiftKey && selected >= 0 && i !== selected && current?.op === "layer" && s.op === "layer")
                            second(i);
                          else choose(i);
                        }}
                      >
                        <Icon
                          style={{ color: color((p.items.slice(0, i + 1).filter((t) => t.op === "layer").length - 1) * 2) }}
                        />
                        <span>
                          {s.op !== "layer" ? s.op + " · " : ""}
                          {s.name}
                        </span>
                      </button>
                      <button
                        title={hidden.includes(i) ? "Show solid" : "Hide in viewport · still solved"}
                        onClick={() => hide(hidden.includes(i) ? hidden.filter((j) => i !== j) : [...hidden, i])}
                      >
                        {hidden.includes(i) ? <EyeOff /> : <Eye />}
                      </button>
                    </div>
                  );
                })}
                {hidden.length > 0 && <button onClick={() => hide([])}>Show all</button>}
              </div>
              {multi >= 0 && (
                <Group name={"Combine with " + p.items[multi].name}>
                  <div className="segments3">
                    {(["union", "subtract", "intersect"] as const).map((op) => (
                      <button
                        key={op}
                        disabled={p.items[multi + 1]?.op !== undefined && p.items[multi + 1].op !== "layer"}
                        onClick={() =>
                          edit(
                            (d) => {
                              const [operand] = d.items.splice(multi, 1);
                              operand.op = op;
                              let at = selected - (multi < selected ? 1 : 0) + 1;
                              while (d.items[at] && d.items[at].op !== "layer") at++;
                              d.items.splice(at, 0, operand);
                            },
                            selected - (multi < selected ? 1 : 0),
                          )
                        }
                      >
                        {op}
                      </button>
                    ))}
                  </div>
                </Group>
              )}
              <Group name={current ? kinds[current.kind] : "Domain"}>
                {current && (
                  <>
                    <input
                      aria-label="Solid name"
                      key={selected + current.name}
                      defaultValue={current.name}
                      maxLength={50}
                      onBlur={(e) => {
                        if (e.target.value !== current.name) edit((d) => (d.items[selected].name = e.target.value));
                      }}
                    />
                    <div className="row">
                      {[-1, 1].map((offset) => (
                        <button
                          key={offset}
                          title={offset < 0 ? "Move up" : "Move down"}
                          disabled={
                            !p.items[selected + offset] ||
                            (offset === -1 && selected === 1 && current.op !== "layer") ||
                            (offset === 1 && selected === 0 && p.items[1]?.op !== "layer")
                          }
                          onClick={() =>
                            edit((d) => {
                              d.items.splice(selected + offset, 0, ...d.items.splice(selected, 1));
                            }, selected + offset)
                          }
                        >
                          {offset < 0 ? <ArrowUp /> : <ArrowDown />}
                        </button>
                      ))}
                      <button title="Duplicate" disabled={p.items.length >= 24} onClick={duplicate}>
                        <Copy />
                      </button>
                      <button title="Delete solid" onClick={() => remove()}>
                        <Trash2 />
                      </button>
                    </div>
                    {selected > 0 && (
                      <Choice
                        label="Combine"
                        value={current.op}
                        choices={{ layer: "Layer", union: "Union", subtract: "Subtract", intersect: "Intersect" }}
                        onChange={(s) => edit((d) => (d.items[selected].op = s as Body["op"]))}
                      />
                    )}
                    {axes.map((a, i) => (
                      <NumberBox
                        key={a}
                        label={"Center " + a}
                        unit="µm"
                        value={current.center[i]}
                        onChange={(v) => edit((d) => (d.items[selected].center[i] = v))}
                      />
                    ))}
                  </>
                )}
                {axes.map((a, i) => {
                  const round = current && (current.kind === "cylinder" || current.kind === "sphere");
                  if (round && (i === 1 || (i === 2 && current.kind === "sphere"))) return null;
                  return (
                    <NumberBox
                      key={a}
                      label={round && i === 0 ? "Diameter" : i === 2 ? "Depth" : "Size " + a}
                      unit="µm"
                      value={(current ?? p).size[i]}
                      min={0.001}
                      onChange={(v) =>
                        edit((d) => {
                          const size = (d.items[selected] ?? d).size;
                          size[i] = v;
                          if (round && i === 0) {
                            size[1] = v;
                            if (current.kind === "sphere") size[2] = v;
                          }
                        })
                      }
                    />
                  );
                })}
                {current && (current.kind === "box" || current.kind === "extrusion") && (
                  <NumberBox
                    label="Rotation Z"
                    unit="°"
                    value={current.angle ?? 0}
                    min={-360}
                    max={360}
                    onChange={(v) => edit((d) => (d.items[selected].angle = v))}
                  />
                )}
                {current?.kind === "extrusion" && (
                  <label className="footprint">
                    Footprint · normalized xy
                    <textarea
                      key={JSON.stringify(current.points)}
                      defaultValue={current.points.map((pt) => pt.join(", ")).join("\n")}
                      onBlur={(e) => {
                        const points = e.target.value
                          .trim()
                          .split("\n")
                          .map((row) => row.split(",").map(Number));
                        if (
                          points.length < 3 ||
                          points.length > 32 ||
                          points.some((pt) => pt.length !== 2 || pt.some((v) => !Number.isFinite(v) || Math.abs(v) > 0.5))
                        )
                          return fail("Use 3–32 x,y lines with coordinates from −0.5 to 0.5.");
                        edit((d) => (d.items[selected].points = points as [number, number][]));
                      }}
                    />
                  </label>
                )}
              </Group>

              {(!current || current.op === "layer") && <Assignment p={p} edit={edit} selected={selected} />}
            </>
          )}
          {mode === "Materials" && <Materials3 key={selected} p={p} edit={edit} selected={selected} select={select} />}
          {mode === "Physics" && (
            <>
              <Group name="Equations">
                <select
                  aria-label="3D physics"
                  value={p.physics}
                  onChange={(e) =>
                    edit((d) => {
                      d.physics = e.target.value as Volume["physics"];
                      if (d.physics === "scattering" && !d.waveSteps && count > 512) d.waveSteps = d.order === 2 ? 4 : 6.5;
                      if (d.physics === "wave" && count > 1500) d.grid = [6, 6, 20];
                    })
                  }
                >
                  {Object.entries(physics).map(([k, n]) => (
                    <option key={k} value={k}>
                      {n}
                    </option>
                  ))}
                </select>
                {(wave || scattering) && (
                  <Choice
                    label="Linear solver"
                    value={p.linearSolver ?? "auto"}
                    choices={{ auto: "Automatic", direct: "Sparse LU", iterative: "GMRES" }}
                    onChange={(v) => edit((d) => (d.linearSolver = v as Volume["linearSolver"]))}
                  />
                )}
                {electric && (
                  <>
                    {!p.contacts?.terminal && !p.contacts?.ground && (
                      <Choice
                        label="Electrodes"
                        value={p.electrodes}
                        choices={{ x: "−x → +x", y: "−y → +y", z: "−z → +z" }}
                        onChange={(s) =>
                          edit((d) => {
                            d.electrodes = s;
                            if (d.contacts) {
                              delete d.contacts.terminal;
                              delete d.contacts.ground;
                            }
                          })
                        }
                      />
                    )}
                    <NumberBox label="Bias" value={p.voltage} unit="V" onChange={(v) => edit((d) => (d.voltage = v))} />
                  </>
                )}
                {heat && (
                  <>
                    <NumberBox
                      label="Temperature"
                      value={p.temperature}
                      unit="K"
                      min={0}
                      onChange={(v) => edit((d) => (d.temperature = v))}
                    />
                  </>
                )}
                {(scattering || wave) && (
                  <>
                    <NumberBox
                      label="Vacuum λ"
                      unit="µm"
                      min={0.001}
                      value={p.wavelength}
                      onChange={(v) => edit((d) => (d.wavelength = v))}
                    />
                    {scattering ? (
                      <>
                        {["Azimuth", "Elevation", "Polarization"].map((label, i) => (
                          <NumberBox
                            key={label}
                            label={label}
                            unit="°"
                            min={-360}
                            max={360}
                            value={p.angles?.[i] ?? 0}
                            onChange={(v) =>
                              edit((d) => {
                                d.angles ??= [0, 0, 0];
                                d.angles[i] = v;
                              })
                            }
                          />
                        ))}
                        <NumberBox
                          label="Ellipticity"
                          unit="°"
                          min={-45}
                          max={45}
                          value={p.ellipticity ?? 0}
                          onChange={(v) => edit((d) => (d.ellipticity = v))}
                        />
                        <p>
                          <span style={{ color: "#f5b35e" }}>k</span> from +X toward +Y, elevation toward +Z.
                          <br />
                          <span style={{ color: "#52d5ef" }}>E</span> rotates about k · 1 V/m
                          <br />
                          0° linear · ±45° circular
                        </p>
                        <Choice
                          label="PML per side"
                          value={String(p.shell ?? 2)}
                          choices={{ 2: "2 layers", 3: "3 layers", 4: "4 layers", 5: "5 layers", 6: "6 layers" }}
                          onChange={(v) => edit((d) => (d.shell = Number(v)))}
                        />
                        <Choice
                          label="Nédélec"
                          value={String(p.order ?? 1)}
                          choices={{ 1: "First order", 2: "Local second order" }}
                          onChange={(v) =>
                            edit((d) => {
                              d.order = Number(v);
                              if (d.waveSteps) d.waveSteps = d.order === 2 ? 4 : 6.5;
                            })
                          }
                        />
                        {p.order === 2 && <p>Enriches scatterer edges and faces. Limit 16,000 tetrahedra.</p>}
                      </>
                    ) : (
                      <>
                        <Choice
                          label="Output"
                          value={String(p.pml)}
                          choices={{ 0: "Matched", 4: "PML · 4", 8: "PML · 8", 12: "PML · 12", 16: "PML · 16" }}
                          onChange={(s) => edit((d) => (d.pml = Number(s)))}
                        />
                        <p>
                          +z TEM · E along y<br />
                          PEC ±y · PMC ±x · 1 V/m
                        </p>
                        {unsupported && <p className="warn">Higher modes may propagate. Powers include only TEM.</p>}
                      </>
                    )}
                  </>
                )}
              </Group>

              {!wave && !scattering && (
                <Boundaries
                  p={p}
                  edit={edit}
                  r={mesh}
                  contact={activeContact}
                  pick={chooseContact}
                  scope={scope}
                  setScope={setScope}
                  single={single}
                  toggle={toggle}
                />
              )}
            </>
          )}
          {mode === "Mesh" && (
            <>
              <Sizing p={p} edit={edit} targets={mesh?.localTargets} />
              {scattering && <ResourcePanel p={p} mesh={mesh} edit={edit} />}
              {!scattering && mesh && (
                <p>
                  {p.grid.join(" × ")} intervals · {mesh.quality.total.toLocaleString()} tetrahedra
                </p>
              )}
              {wave && <p className="warn">Check convergence before interpreting TEM powers.</p>}
              <details>
                <summary>Advanced intervals</summary>
                <Group name="Base intervals">
                  {axes.map((a, i) => (
                    <NumberBox
                      key={a}
                      label={"N" + a}
                      integer
                      value={p.grid[i]}
                      min={2}
                      max={scattering ? 2147483647 : 48}
                      onChange={(v) =>
                        edit((d) => {
                          delete d.waveSteps;
                          d.grid[i] = v;
                        })
                      }
                    />
                  ))}
                  <p>
                    {result?.quality.total.toLocaleString() ?? "…"} tetrahedra
                    {scattering || (wave && p.pml > 0) ? " with PML" : ""}
                  </p>
                </Group>
              </details>
              {result && (
                <Group name="Mesh quality">
                  <div className="quality-bars" aria-label="Mean-ratio distribution">
                    {result.quality.histogram.map((n, i) => (
                      <span
                        key={i}
                        style={{ height: Math.max(n ? 2 : 0, (100 * n) / Math.max(...result.quality.histogram)) + "%" }}
                        title={`${i / 10}–${(i + 1) / 10} · ${n.toLocaleString()} tetrahedra`}
                      />
                    ))}
                  </div>
                  <div className="quality-row">
                    <span>0</span>
                    <span>Mean ratio</span>
                    <span>1</span>
                  </div>
                  <div className="quality-row">
                    <span>Min / median</span>
                    <b>
                      {numeric(result.quality.minimum, 3)} / {numeric(result.quality.median, 3)}
                    </b>
                  </div>
                  <div className="quality-row">
                    <span>Max aspect ratio</span>
                    <b>{numeric(result.quality.aspect, 3)}</b>
                  </div>
                  {result.quality.histogram[0] > 0 && (
                    <p className="warn">{result.quality.histogram[0]} elements below 0.1 · check refinement</p>
                  )}
                </Group>
              )}

              <button disabled={!!stage} onClick={() => calculate(false)}>
                Rebuild mesh
              </button>
            </>
          )}
          {mode === "Study" && (
            <>
              <Study3 p={draft} pending={!!warning || !mesh} issues={issues} jump={jump} study={study} setStudy={setStudy} />
              {scattering && <ResourcePanel p={p} mesh={mesh} edit={edit} />}
              <Group name="Configurations · this tab">
                <div className="row">
                  <input
                    aria-label="Configuration name"
                    placeholder="Study name"
                    value={configName}
                    maxLength={45}
                    onChange={(e) => titleConfig(e.target.value)}
                  />
                  <button
                    title="Keep study inputs"
                    disabled={configs.length >= 12 || !configName.trim()}
                    onClick={() => {
                      saveConfigs([...configs, { name: configName.trim(), project: draft, study }]);
                      titleConfig("");
                    }}
                  >
                    <Plus />
                  </button>
                </div>
                {configs.map((config, i) => (
                  <div className="config3" key={i}>
                    <button
                      title="Restore study inputs"
                      onClick={() => {
                        replace(config.project, -1);
                        setStudy(config.study);
                        setScope(-1);
                        hide([]);
                      }}
                    >
                      {config.name}
                      <small>{config.study.kind}</small>
                    </button>
                    <button title="Remove configuration" onClick={() => saveConfigs(configs.filter((_, k) => k !== i))}>
                      <Trash2 />
                    </button>
                  </div>
                ))}
              </Group>
            </>
          )}
          {mode === "Results" && (
            <>
              {!run ? (
                <>
                  <p>Run a study to inspect fields and measurements.</p>
                </>
              ) : (
                <>
                  <div className="run-heading">
                    {runs.length > 1 ? (
                      <Choice
                        label="Solution"
                        choices={Object.fromEntries(runs.map((o) => [o.id, "#" + o.id + " · " + o.time]))}
                        value={String(run.id)}
                        onChange={(v) => displayRun(runs.find((r) => r.id === +v)!)}
                      />
                    ) : (
                      <div className="spread">
                        <b>Run #{run.id}</b>
                        <span>{run.time}</span>
                      </div>
                    )}
                    <p>
                      {physics[run.project.physics]} · {run.data.cells.length.toLocaleString()} elements
                    </p>
                  </div>
                  {stale && (
                    <div className="stale3">
                      Viewing saved inputs{" "}
                      <button
                        onClick={() => {
                          replace(run.project, -1);
                          go("Geometry");
                        }}
                      >
                        Restore
                      </button>
                    </div>
                  )}
                  {runs.length > 1 && (
                    <Choice
                      label="Compare with"
                      value={String(refId)}
                      choices={{
                        0: "None",
                        ...Object.fromEntries(runs.filter((r) => r !== run).map((o) => [o.id, "#" + o.id + " · " + o.time])),
                      }}
                      onChange={(v) => {
                        compareTo(+v);
                        paired(true);
                        range(false);
                        if (view === "Streamlines") show("Slice");
                      }}
                    />
                  )}
                  {reference && delta && (
                    <Choice
                      label="Comparison"
                      value={pair ? "pair" : "diff"}
                      choices={{ pair: "Side by side", diff: "Subtract" }}
                      onChange={(v) => paired(v === "pair")}
                    />
                  )}
                  {reference && !delta && <p className="warn">Matching field and domain required. Showing original.</p>}
                  {result?.fields.length ? (
                    <>
                      <section className="reading3">
                        {field && <FieldSummary field={field} min={min} max={max} />}
                        {result.resources?.elapsedSeconds !== undefined && (
                          <div className="metric">
                            Solve time<b>{numeric(result.resources.elapsedSeconds, 3)} s</b>
                          </div>
                        )}
                        {result.resources && result.peakBytes && (
                          <div className="metric">
                            Worker peak<b>{Math.ceil(result.peakBytes / 1048576).toLocaleString()} MiB</b>
                          </div>
                        )}
                        {result.linearSolve && (
                          <p>
                            {result.linearSolve.method === "iterative"
                              ? "GMRES · " + result.linearSolve.iterations + " iterations"
                              : result.linearSolve.method === "zero"
                                ? "Zero source"
                                : "Sparse LU"}
                          </p>
                        )}
                        {result.metrics.map(([key, value]) => (
                          <div className="metric" key={key}>
                            {key}
                            <b>{numeric(value, 6)}</b>
                          </div>
                        ))}
                        {wave && (
                          <>
                            <div className="metric">
                              TEM power sum<b>{numeric(balance, 6)}</b>
                            </div>
                            {balance > 1.001 && (
                              <p className="warn">Power exceeds input. Check grid and termination convergence.</p>
                            )}
                            <p>Port powers · |S₁₁|² and |S₂₁|²</p>
                          </>
                        )}
                        {wave && result.metrics.at(-1)![1] < 8 && (
                          <p className="warn">Under 8 steps per material wavelength. Refine before interpreting powers.</p>
                        )}
                      </section>
                      {result.farField && (
                        <Group name="Far field · µm²/sr">
                          <FarPattern rows={result.farField} angles={p.angles} elliptical={!!p.ellipticity} />
                          <button
                            className="soft"
                            onClick={() =>
                              download(
                                [
                                  "sx,sy,sz,differential_um2_per_sr,weight_sr",
                                  ...result.farField!.map((row) => row.join(",")),
                                ].join("\n"),
                                p.name + "-far-field.csv",
                              )
                            }
                          >
                            Export angular data
                          </button>
                          <p className="warn">Check mesh convergence in Study. Vary PML thickness separately.</p>
                        </Group>
                      )}
                      <Convergence runs={runs} run={run} />
                      {report.length > 0 && (
                        <Group name="Study series">
                          {report.map((line, i) => (
                            <p key={i}>{line}</p>
                          ))}
                        </Group>
                      )}
                      <section className="measure3">
                        {field && <ProbeInput key={run.id} size={p.size} add={inspect} />}
                        {field &&
                          probes.map((probe, i) => (
                            <div key={i}>
                              <div className="v-probe">
                                <div className="spread">
                                  Probe {i + 1} · µm<button onClick={() => setProbes(probes.filter((_, k) => k !== i))}>×</button>
                                </div>
                                <code>{probe.map((v) => numeric(v, 4)).join(", ")}</code>
                                <strong>
                                  {numeric(interpolate(result, field.values, probe, field.corner), 6)} {field.unit}
                                </strong>
                              </div>
                            </div>
                          ))}
                        {field && probes.length > 1 && <Profile points={probes} r={result} field={field} />}
                        {field && (
                          <details>
                            <summary>Integrate field</summary>
                            <Integrals key={run.id} p={p} r={result} field={field} />
                          </details>
                        )}
                        {field && min === max && <p className="warn">Constant field. Use Slice.</p>}
                        <button
                          className="fields-export"
                          onClick={() => download(JSON.stringify({ project: p, ...result }), p.name + "-fields.json")}
                        >
                          <Download />
                          Export fields
                        </button>
                      </section>
                    </>
                  ) : null}
                </>
              )}
            </>
          )}
        </aside>
        <div
          className="splitter"
          onPointerDown={(e) => {
            const el = e.currentTarget;
            el.setPointerCapture(e.pointerId);
            el.onpointermove = (ev) => width(Math.max(255, Math.min(460, ev.clientX)));
            el.onlostpointercapture = () => (el.onpointermove = null);
          }}
        />
        <section className="v-center">
          <div className="v-tools">
            {mode === "Geometry" && (
              <>
                {(["select", "translate", "scale", "rotate"] as const).map((t, i) => {
                  const Icon = [MousePointer2, Move3d, Scaling, RotateCw][i];
                  return (
                    <button
                      key={t}
                      aria-pressed={tool === t}
                      disabled={i > 0 && (!current || (i === 3 && !["box", "extrusion"].includes(current.kind)))}
                      onClick={() => changeTool(t)}
                    >
                      <Icon />
                      {["Select", "Move", "Scale", "Rotate Z"][i]}
                    </button>
                  );
                })}
                <button aria-pressed={snap} title="Snap to increments" onClick={() => snapping(!snap)}>
                  <Magnet />
                  Snap
                </button>
              </>
            )}
            {mode === "Materials" && <span>Color by material</span>}
            {mode === "Physics" && (
              <span>
                {scattering
                  ? "Plane wave · PML on all six sides"
                  : wave
                    ? "TEM · Input −Z → Output +Z"
                    : "Assign " + activeContact + " · " + (scope === -1 ? "domain planes" : "fitted mesh")}
              </span>
            )}
            {mode === "Study" && (
              <span>
                {physics[p.physics]} · {study.kind}
              </span>
            )}
            {mode === "Mesh" &&
              ["wire", "quality", "poor", "size"].map((k, i) => (
                <button key={k} aria-pressed={quality === k} onClick={() => qualityMode(k)}>
                  {["Elements", "Quality", "Below 0.1", "Cell size"][i]}
                </button>
              ))}
            {mode === "Results" &&
              field &&
              views
                .slice(2)
                .filter((v) => (v !== "Surface" || !!p.items.length) && (v !== "Streamlines" || (flow && !delta)))
                .map((v) => (
                  <button
                    key={v}
                    aria-pressed={view === v}
                    onClick={() => {
                      if (v === "Streamlines" && !field.vectors) pick(result!.fields.findIndex((f) => f.vectors));
                      show(v);
                    }}
                  >
                    {v}
                  </button>
                ))}
            <span className="grow" />
            {viewing && (
              <button className="plot-trigger" popoverTarget="plot-settings" aria-label="Plot settings" title="Plot settings">
                <SlidersHorizontal />
                <span>Plot settings</span>
              </button>
            )}
            <button
              title={expanded ? "Restore panels" : "Focus viewport"}
              onClick={() => {
                toggleLeft(expanded);
              }}
            >
              {expanded ? <Minimize2 /> : <Maximize2 />}
            </button>
          </div>
          {viewing && (
            <div popover="auto" role="dialog" aria-label="Plot settings" id="plot-settings">
              <div className="spread">
                <strong>Plot settings</strong>
                <button popoverTarget="plot-settings" popoverTargetAction="hide" aria-label="Close plot settings">
                  <X />
                </button>
              </div>
              <div className="group">
                {!signed && (
                  <label>
                    Color scale
                    <select
                      aria-label="Color scale"
                      value={options.palette}
                      onChange={(e) => configure({ ...options, palette: e.target.value })}
                    >
                      {["Viridis", "Ocean", "Thermal", "Gray"].map((n) => (
                        <option key={n}>{n}</option>
                      ))}
                    </select>
                  </label>
                )}
                {view === "Surface" && !field?.corner && surface && p.items.length === 1 && (
                  <button
                    aria-pressed={options.local}
                    onClick={() => configure({ ...options, local: !options.local })}
                    title="Fit color limits to interpolated surface values"
                  >
                    Surface range
                  </button>
                )}
                {view === "Surface" && flow && (!delta || pair) && (
                  <button
                    aria-pressed={options.paths}
                    title={flow.name + " streamlines"}
                    onClick={() => configure({ ...options, paths: !options.paths })}
                  >
                    <Waypoints />
                    {flow.name} lines
                  </button>
                )}
                {supportsSampling && field.cellValues && (
                  <Choice
                    label="Sampling"
                    value={method}
                    choices={{
                      ...(quadratic ? { quadratic: "Quadratic · by material" } : {}),
                      material: "By material",
                      raw: "Raw elements",
                      nodal: "Smooth across all",
                    }}
                    onChange={(value) => {
                      setSampling(value);
                      range(false);
                      logarithm(false);
                    }}
                  />
                )}
                {supportsSampling && delta && !pair && rawField?.cellValues && <p>Subtract compares nodal averages.</p>}
                {view === "Slice" && (
                  <>
                    <label>
                      Three planes
                      <input
                        type="checkbox"
                        checked={options.cross}
                        onChange={(e) => configure({ ...options, cross: e.target.checked })}
                      />
                    </label>
                    {field.vectors && (
                      <Choice
                        label="Direction arrows"
                        value={String(options.arrows)}
                        choices={{ 0: "Off", 6: "Sparse", 12: "Normal", 18: "Dense" }}
                        onChange={(v) => configure({ ...options, arrows: +v })}
                      />
                    )}
                  </>
                )}
                {["Slice", "Clip"].includes(view) && (
                  <label>
                    Mesh overlay
                    <input
                      type="checkbox"
                      checked={options.overlay}
                      onChange={(e) => configure({ ...options, overlay: e.target.checked })}
                    />
                  </label>
                )}
                <label>
                  Manual limits
                  <input
                    type="checkbox"
                    checked={manual}
                    onChange={(e) => {
                      range(e.target.checked);
                      lower(min);
                      upper(max);
                    }}
                  />
                </label>
                {manual && (
                  <>
                    <NumberBox label="Lower" value={+low.toPrecision(9)} onChange={lower} />
                    <NumberBox label="Upper" value={+high.toPrecision(9)} onChange={upper} />
                    {high <= low && <p className="warn">Upper must exceed lower.</p>}
                  </>
                )}
                {min > 0 && (
                  <label>
                    Log colors
                    <input type="checkbox" checked={log} onChange={(e) => logarithm(e.target.checked)} />
                  </label>
                )}
              </div>
            </div>
          )}
          {warning && (
            <div role="alert">
              {warning}
              {meshLimit(warning) && (
                <button
                  className="fit-mesh"
                  title="Try coarser spacing and intervals. Review the mesh before solving."
                  onClick={() => calculate(false, false, true)}
                >
                  Fit mesh to budget
                </button>
              )}
            </div>
          )}
          {!warning && issues.length > 0 && mode !== "Study" && mode !== "Results" && (
            <button className="model-warning" onClick={() => jump(issues[0])}>
              <AlertTriangle />
              {issues[0].message}
              <ArrowRight />
            </button>
          )}
          <div ref={canvas} className="v-canvas">
            {!webgl ? (
              <p>Enable WebGL 2 for 3D rendering. Solves and exports remain available.</p>
            ) : cad ? (
              <Cad
                p={draft}
                r={mode === "Physics" || p.items.some((s) => s.op !== "layer") ? mesh : null}
                mode={mode}
                selected={selected}
                hidden={hidden}
                light={light}
                tool={tool}
                snap={snap}
                camera={options.camera}
                revision={options.revision}
                grid={options.grid}
                frame={options.frame}
                contact={activeContact}
                scope={scope}
                single={single}
                choose={choose}
                commit={(i, s) => edit((d) => (d.items[i] = s), i)}
                menu={(id, x, y) => {
                  choose(id);
                  menu([Math.min(x, innerWidth - 190), Math.min(y, innerHeight - 175)]);
                }}
                mark={mark}
              />
            ) : figure ? (
              <div className={otherPlot ? "plots3 twin" : "plots3"}>
                <div>
                  {otherPlot && <strong>#{runId}</strong>}
                  <Chart
                    fig={figure}
                    interactive
                    click={({ x, y, z, data }) => {
                      if (viewing && typeof z === "number" && [x, y, z].every(Number.isFinite) && data?.type !== "scatter3d") {
                        inspect([x, y, z]);
                        toggleLeft(true);
                      }
                    }}
                  />
                </div>
                {otherPlot && (
                  <div>
                    <strong>#{refId}</strong>
                    <Chart fig={otherPlot} interactive />
                  </div>
                )}
              </div>
            ) : (
              <p>
                {error
                  ? "Adjust the model to rebuild the mesh."
                  : stage || (mode === "Results" && !run ? "Choose Solve to compute the first solution." : "Updating geometry")}
              </p>
            )}
            {(figure || cad) && webgl && (
              <>
                <div className="view-corner">
                  <strong>{viewing ? field.name : view === "Mesh" ? "Finite element mesh" : p.name}</strong>
                  <span>
                    {viewing
                      ? view === "Surface"
                        ? field.corner
                          ? "Fitted faces · " + field.unit
                          : "Interpolated on boundary"
                        : view === "Streamlines"
                          ? "Interpolated trajectories"
                          : view + " · " + field.unit
                      : view === "Mesh"
                        ? result!.cells.length.toLocaleString() + " tetrahedra"
                        : p.size.join(" × ") + " µm"}
                  </span>
                </div>
                <div className="view-cameras">
                  {cameraButtons.map((key) => (
                    <button
                      key={key}
                      title={key === "iso" ? "Reset isometric view" : "Look along " + key}
                      onClick={() => configure({ ...options, camera: key, revision: options.revision + 1 })}
                    >
                      {key === "iso" ? <Orbit /> : key.toUpperCase()}
                    </button>
                  ))}
                </div>
                <div className="view-actions">
                  <button
                    title="Axes and grid"
                    aria-pressed={options.grid}
                    onClick={() => configure({ ...options, grid: !options.grid })}
                  >
                    <Grid3X3 />
                  </button>
                  <button
                    title="Domain frame"
                    aria-pressed={options.frame}
                    onClick={() => configure({ ...options, frame: !options.frame })}
                  >
                    <Scan />
                  </button>
                  <button
                    title="Download plot as PNG"
                    onClick={async () => {
                      const el = canvas.current?.querySelector<HTMLElement>(".chart");
                      const design = canvas.current?.querySelector<HTMLCanvasElement>(".cad canvas");
                      if (design) {
                        const a = document.createElement("a");
                        a.href = design.toDataURL();
                        a.download = p.name + ".png";
                        a.click();
                        return;
                      }
                      if (el && window.Plotly)
                        try {
                          const plot = new Image();
                          plot.src = await window.Plotly.toImage(el, { format: "png", width: 1200, height: 840, scale: 1.5 });
                          await plot.decode();
                          const sheet = document.createElement("canvas");
                          sheet.width = 1800;
                          sheet.height = 1350;
                          const pen = sheet.getContext("2d")!;
                          pen.fillStyle = light ? "#ffffff" : "#101a28";
                          pen.fillRect(0, 0, sheet.width, sheet.height);
                          pen.fillStyle = light ? "#152535" : "#e0eaf8";
                          pen.font = "600 30px system-ui";
                          pen.fillText(p.name + "  ·  " + view, 42, 48, 1650);
                          pen.font = "22px system-ui";
                          pen.fillStyle = light ? "#435972" : "#a8c6df";
                          const quantity = viewing ? field.name + " (" + field.unit + ")" : p.size.join(" × ") + " µm";
                          const extra = view === "Surface" && options.paths && flow ? "  ·  " + flow.name + " lines" : "";
                          pen.fillText(physics[p.physics] + "  ·  " + quantity + extra, 42, 85, 1650);
                          pen.drawImage(plot, 0, 90, 1800, 1260);
                          const anchor = document.createElement("a");
                          anchor.href = sheet.toDataURL("image/png");
                          anchor.download = p.name + "-" + view + ".png";
                          anchor.click();
                        } catch {
                          fail("Could not export this plot.");
                        }
                    }}
                  >
                    <Camera />
                  </button>
                </div>
              </>
            )}
          </div>
          <div className="v-controls">
            {view !== "Solids" && view !== "Mesh" && field && (
              <select
                aria-label="3D field"
                value={fieldIndex}
                onChange={(e) => {
                  pick(+e.target.value);
                  range(false);
                  logarithm(false);
                }}
              >
                {result!.fields.map((f, i) => (
                  <option key={i} value={i} disabled={view === "Streamlines" && !f.vectors}>
                    {f.name} · {f.unit}
                  </option>
                ))}
              </select>
            )}
            {view === "Mesh" &&
              ["Full mesh", "Solids", "Section"].map((name) => (
                <button
                  key={name}
                  disabled={name === "Solids" && !p.items.length}
                  aria-pressed={meshView === name}
                  onClick={() => setMeshView(name)}
                >
                  {name}
                </button>
              ))}
            {view === "Mesh" && quality === "poor" && result && !result.quality.histogram[0] && (
              <span>No elements below 0.1</span>
            )}
            {(["Slice", "Clip", "Streamlines"].includes(view) || (view === "Mesh" && meshView === "Section")) && (
              <>
                {axes.map((a, i) => (
                  <button aria-pressed={axis === i} key={a} onClick={() => orient(i)}>
                    {a.toUpperCase()}
                  </button>
                ))}
                <input
                  aria-label="Plane position"
                  type="range"
                  min={view === "Clip" || view === "Mesh" ? 1 : 0}
                  max={1000}
                  value={sample}
                  onChange={(e) => move(+e.target.value / 1000)}
                />
                <span>{numeric((sample / 1000 - 0.5) * p.size[axis])} µm</span>
              </>
            )}
            {["Isosurface", "Volume"].includes(view) && field && (
              <>
                <span>Level</span>
                <input
                  aria-label="Threshold"
                  type="range"
                  min={0.01}
                  max={0.99}
                  step={0.01}
                  value={level}
                  onChange={(e) => threshold(+e.target.value)}
                />
                <span>
                  {numeric(min + level * (max - min))} {field.unit}
                </span>
              </>
            )}
            {view === "Solids" && (
              <span>
                {mode === "Physics"
                  ? "Boundary preview"
                  : current
                    ? current.name + " · " + current.size.join(" × ") + " µm"
                    : mode === "Geometry" && p.items.length > 1
                      ? "Shift-click two layers to combine"
                      : "Select a solid"}{" "}
                · Drag to orbit · Scroll to zoom
              </span>
            )}
          </div>
        </section>
      </section>
      {context && (
        <div
          className="pop3"
          style={{ left: context[0], top: context[1] }}
          onPointerDown={(e) => e.stopPropagation()}
          onClick={() => menu(null)}
        >
          <button onClick={duplicate}>Duplicate</button>
          <button onClick={() => hide(p.items.map((_, j) => j).filter((j) => j !== selected))}>Isolate</button>
          <button onClick={remove}>Delete</button>
        </div>
      )}
      {library && (
        <Modal heading="3D examples" close={() => browse(false)}>
          <Gallery
            catalog={volumeCatalog}
            note="Replaces current model and results"
            open={(name) => {
              load(preset(name));
              orient(2);
              move(0.5);
              browse(false);
            }}
          />
        </Modal>
      )}
      {keymap && (
        <div className="cover3" onClick={() => commands(false)}>
          <div className="pop3">
            {modes.map((m) => (
              <button key={m} onClick={() => go(m)}>
                {m}
              </button>
            ))}
            {Object.keys(kinds).map((k) => (
              <button key={k} onClick={() => create(k as Body["kind"])}>
                Add {k}
              </button>
            ))}
          </div>
        </div>
      )}
      <footer>
        <span className={"v-state" + (stage ? " busy" : warning ? " issue" : "")}>
          {stage ||
            (warning ? "Check model" : stale ? "Saved result · model differs" : result?.fields.length ? "Solved" : "Ready")}
        </span>
        <span>{result ? result.points.length.toLocaleString() + " nodes" : ""}</span>
        {result && <span>{result.cells.length.toLocaleString()} tetrahedra</span>}
        <span className="grow" />
        <PhysicsMark kind={p.physics} label />
      </footer>
    </div>
  );
}

function FarPattern({
  rows,
  angles,
  elliptical,
}: {
  elliptical: boolean;
  angles?: Vec;
  rows: NonNullable<VolumeResult["farField"]>;
}) {
  const [a, e] = (angles ?? [0, 0, 0]).map((v) => (v * Math.PI) / 180);
  const direction = [Math.cos(a) * Math.cos(e), Math.sin(a) * Math.cos(e), Math.sin(e)];
  const peak = Math.max(...rows.map((row) => row[3]));
  const n = Math.sqrt(rows.length / 2);
  return (
    <>
      <svg
        role="img"
        aria-label="Differential scattering in electric and magnetic planes"
        viewBox="0 0 260 218"
        style={{ width: "100%" }}
      >
        {[30, 60, 90].map((r) => (
          <circle key={r} cx="130" cy="109" r={r} fill="none" stroke="currentColor" opacity=".24" />
        ))}
        <path d="M40 109h180 M130 19v180" stroke="currentColor" opacity=".3" />
        <g fontSize="11" fill="currentColor" textAnchor="middle">
          <text x="237" y="113">
            0°
          </text>
          <text x="19" y="113">
            180°
          </text>
          <text x="130" y="13">
            90°
          </text>
          <text x="130" y="213">
            270°
          </text>
        </g>
        {[0, n / 2].map((offset, i) => {
          const pairs = Array.from({ length: n }, (_, j) => [rows[2 * n * j + offset], rows[2 * n * j + offset + n]]);
          const points = [...pairs.map((pair) => pair[0]), ...pairs.reverse().map((pair) => pair[1])].map((row, j) => {
            const c = Math.max(-1, Math.min(1, row[0] * direction[0] + row[1] * direction[1] + row[2] * direction[2]));
            const radius = peak ? (90 * row[3]) / peak : 0;
            return [130 + radius * c, 109 + (j < n ? -1 : 1) * radius * Math.sqrt(1 - c * c)].join(",");
          });
          return (
            <polygon key={offset} points={points.join(" ")} fill="none" stroke={i ? "#48b6bf" : "#ad8df4"} strokeWidth="2">
              <title>{elliptical ? (i ? "90° cut" : "0° cut") : i ? "H plane" : "E plane"}</title>
            </polygon>
          );
        })}
      </svg>
      <p>
        <span style={{ color: "#ad8df4" }}>{elliptical ? "0° cut" : "E plane"}</span> ·{" "}
        <span style={{ color: "#48b6bf" }}>{elliptical ? "90° cut" : "H plane"}</span> · 0° forward
        <br />
        Outer ring {numeric(peak, 4)} µm²/sr
      </p>
    </>
  );
}
