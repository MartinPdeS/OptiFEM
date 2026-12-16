import { useState } from "react";
import { Box, ArrowRight, Plus, FolderOpen, History, Trash2, ArrowUpRight, PanelsTopLeft, Library, FileBox } from "lucide-react";
import { additions, catalog, ExampleName } from "./catalog";
import { previews } from "./previews";
import { Project } from "./model";

export type LocalCopy = { id: string; model: Project; date: number };
type Props = {
  newDrawing: () => void;
  open: () => void;
  launch: (name: ExampleName) => void;
  examples: () => void;
  resume?: () => void;
  drop: (file: File) => void;
  copies: LocalCopy[];
  load: (copy: LocalCopy) => void;
  remove: (copy: LocalCopy) => void;
};
export function Home({ newDrawing, open, launch, examples, resume, drop, copies, load, remove }: Props) {
  const [over, setOver] = useState(false);
  const [category, choose] = useState("Featured");
  const visible =
    category === "Featured"
      ? [catalog[0], additions[0], additions[1], additions[2], additions[3], additions[5]]
      : category === "New"
        ? additions
        : catalog.filter(([, group]) => group === category);
  return (
    <div
      className="home"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes("Files")) {
          e.preventDefault();
          setOver(true);
        }
      }}
      onDragLeave={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        if (e.dataTransfer.files[0]) drop(e.dataTransfer.files[0]);
      }}
    >
      {over && <div className="drop-zone">Drop a project JSON file to open</div>}
      <div className="home-layout">
        <aside className="start">
          <h1>Workspace</h1>
          <button className="primary" onClick={newDrawing}>
            <Plus />
            New drawing
          </button>
          <button onClick={() => location.assign("/?volume")}>
            <Box />
            3D Studio
          </button>
          <button onClick={open}>
            <FolderOpen />
            Open project
          </button>
          {resume ? (
            <button onClick={resume}>
              <PanelsTopLeft />
              Return to editor
            </button>
          ) : (
            <p className="drop-hint">Or drop a project JSON file here.</p>
          )}
          <h4>
            <History />
            Saved in this browser
          </h4>
          {!copies.length && <p>Use “Keep locally” in the editor to save a model here.</p>}
          {copies.map((copy) => (
            <div key={copy.id} className="local-row">
              <button onClick={() => load(copy)} title={copy.model.name}>
                <FileBox />
                <span>
                  {copy.model.name || "Untitled"}
                  <small>
                    {new Date(copy.date).toLocaleString(undefined, {
                      month: "short",
                      day: "numeric",
                      hour: "numeric",
                      minute: "2-digit",
                    })}
                  </small>
                </span>
              </button>
              <button title="Remove local copy" onClick={() => remove(copy)}>
                <Trash2 />
              </button>
            </div>
          ))}
        </aside>
        <section className="discover">
          <div className="spread">
            <h2>Explore models</h2>
            <button onClick={examples}>
              <Library />
              All {catalog.length} examples <ArrowRight />
            </button>
          </div>
          <div className="categories">
            {["Featured", "New", ...new Set(catalog.map(([, group]) => group))].map((group) => (
              <button key={group} aria-pressed={category === group} onClick={() => choose(group)}>
                {group}
              </button>
            ))}
          </div>
          <div className="home-grid">
            {visible.map(([name, group, hint]) => (
              <button className="model" key={name} onClick={() => launch(name)}>
                <img src={previews[name]} alt="" />
                <span className="caption">{group}</span>
                <strong>
                  {name}
                  <ArrowUpRight />
                </strong>
                <span>{hint}</span>
              </button>
            ))}
          </div>
          <p>Computed previews · Each field uses its own color range</p>
        </section>
      </div>
    </div>
  );
}
