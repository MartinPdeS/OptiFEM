import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { Sun, Moon, FolderOpen, Save, Plus, X, Keyboard, Library } from "lucide-react";
import { Gallery } from "./gallery";
import { project, ExampleName } from "./catalog";
import { blank, parse, Project, download } from "./model";
import { Modal } from "./controls";
import { Workspace } from "./workspace";
import { Preset, Study } from "./presets";
import "./app.css";
type Doc = Project | Study;
type Tab = { id: number; doc: Doc; dirty: boolean };
const study: Study = { optifem: 1, settings: { preset: "EME cavity" } };
const label = (d: Doc) => ("format" in d ? d.name : d.settings.preset);
for (const edge of ["left", "right"]) {
  const size = Number(localStorage.getItem("optifem-" + edge));
  if (size > 150 && size < 650) document.documentElement.style.setProperty("--" + edge, size + "px");
}
function App() {
  const [tabs, update] = useState<Tab[]>([{ id: 1, doc: location.pathname === "/examples" ? study : blank(), dirty: false }]),
    [id, focus] = useState(1);
  const seq = useRef(1),
    input = useRef<HTMLInputElement>(null);
  const [modal, show] = useState(""),
    [light, theme] = useState(localStorage.getItem("theme") === "light");
  document.documentElement.classList.toggle("light", light);
  const active = tabs.find((t) => t.id === id)!;
  useEffect(() => {
    document.querySelector(".tabs .active")?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [id]);
  function launch(name: ExampleName) {
    add(name === "EME cavity" ? study : project(name));
  }
  function add(doc: Doc) {
    const id = ++seq.current;
    update((ts) => [...ts, { id, doc, dirty: false }]);
    focus(id);
    show("");
  }
  function edit(id: number, doc: Doc, dirty = true) {
    update((ts) => ts.map((t) => (t.id === id ? { id, doc, dirty } : t)));
  }
  function close(t: Tab) {
    if (t.dirty && !confirm("Discard changes to " + label(t.doc) + "?")) return;
    const next = tabs.filter((x) => x !== t);
    update(next);
    if (!next.length) add(blank());
    else if (id === t.id) focus(next.at(-1)!.id);
  }
  function save(doc: Doc) {
    download(JSON.stringify(doc, null, 2), (label(doc) || "project") + ".json");
    edit(id, doc, false);
  }
  useEffect(() => {
    function warn(e: BeforeUnloadEvent) {
      if (tabs.some((t) => t.dirty)) {
        e.preventDefault();
        e.returnValue = true;
      }
    }
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [tabs]);
  async function open(file?: File) {
    if (!file) return;
    try {
      if (file.size > 128 * 1024) throw Error();
      const doc = JSON.parse(await file.text());
      if (doc.optifem === 1) {
        const info = (await (await fetch("/api/examples")).json())[doc.settings.preset];
        if (
          !info?.settings ||
          !info.symmetries.includes(doc.settings.symmetry) ||
          Object.keys(doc.settings).length !== Object.keys(info.settings).length ||
          Object.keys(info.settings).some((k) => typeof info.settings[k] !== typeof doc.settings[k])
        )
          throw Error();
        add(doc);
      } else add(parse(doc));
    } catch {
      show("Unsupported project file");
    }
  }
  return (
    <>
      <header className="bar">
        <img src={"/assets/logo-" + (light ? "light" : "dark") + ".svg"} alt="OptiFEM" />
        <button title="New project" onClick={() => add(blank())}>
          <Plus />
          <span>New</span>
        </button>
        <button title="Open project" onClick={() => input.current?.click()}>
          <FolderOpen />
          <span>Open</span>
        </button>
        <input
          hidden
          ref={input}
          type="file"
          accept=".json"
          onChange={(e) => {
            open(e.target.files?.[0]);
            e.target.value = "";
          }}
        />
        <button
          title="Save project"
          disabled={"settings" in active.doc && !active.doc.settings.order}
          onClick={() => save(active.doc)}
        >
          <Save />
          <span>Save</span>
        </button>
        <button className="browse" title="Examples" onClick={() => show("Examples")}>
          <Library />
          <span>Examples</span>
        </button>
        <div className="tabs">
          {tabs.map((t) => (
            <div key={t.id} className={id === t.id ? "active" : ""}>
              {id === t.id && "format" in t.doc ? (
                <input
                  aria-label="Project name"
                  maxLength={80}
                  value={t.doc.name}
                  onChange={(e) => edit(t.id, { ...(t.doc as Project), name: e.target.value })}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") e.currentTarget.blur();
                  }}
                />
              ) : (
                <button onClick={() => focus(t.id)}>{label(t.doc) || "Untitled"}</button>
              )}
              {t.dirty && <i title="Unsaved changes" />}
              <button title="Close project" onClick={() => close(t)}>
                <X />
              </button>
            </div>
          ))}
          <button title="Add tab" onClick={() => add(blank())}>
            <Plus />
          </button>
        </div>

        <button title="Keyboard shortcuts" onClick={() => show("Keyboard shortcuts")}>
          <Keyboard />
        </button>
        <button
          title="Switch theme"
          onClick={() => {
            localStorage.setItem("theme", light ? "dark" : "light");
            theme(!light);
          }}
        >
          {light ? <Moon /> : <Sun />}
        </button>
      </header>
      {tabs.map(({ id: key, doc }) =>
        "format" in doc ? (
          <Workspace
            key={key}
            initial={doc}
            active={key === id}
            light={light}
            save={save}
            change={(p) => edit(key, p)}
            examples={() => show("Examples")}
            launch={launch}
          />
        ) : (
          <Preset key={key} doc={doc} active={key === id} light={light} change={(p, dirty) => edit(key, p, dirty)} />
        ),
      )}
      {modal && (
        <Modal close={() => show("")} heading={modal === "Examples" ? "Example library" : modal}>
          {modal === "Examples" ? (
            <Gallery open={launch} />
          ) : modal === "Keyboard shortcuts" ? (
            [
              ["Select / pan", "V / H"],
              ["Rectangle / circle", "R / C"],
              ["Ellipse / polygon", "E / P"],
              ["Bypass snapping", "Alt + drag"],
              ["Duplicate", "⌘ / Ctrl + D"],
              ["Run study", "⌘ / Ctrl + Enter"],
              ["Undo / redo", "⌘ / Ctrl + Z / ⇧ Z"],
              ["Save project", "⌘ / Ctrl + S"],
            ].map(([n, k]) => (
              <div key={n} className="metric">
                {n}
                <kbd>{k}</kbd>
              </div>
            ))
          ) : (
            <p>Open a version 1 or 2 OptiFEM JSON file up to 128 KiB.</p>
          )}
        </Modal>
      )}
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
