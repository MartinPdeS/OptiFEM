import { useEffect, useRef, useState } from "react";
import { Project, Result, download, numeric } from "./model";
import { Reference } from "./analysis";
import { run } from "./solver";
import { X, Download, Play, Square } from "lucide-react";

export function pythonScript(p: Project) {
  const literal = JSON.stringify(p, null, 4).replaceAll("'", "\\u0027");
  download(
    `"""Reproduce the resolved Studio cross section at its saved operating point."""
import csv
import json
from pathlib import Path
from OptiFEM.builder import calculate

# Position and size in µm, vacuum wavelength in nm, Pockels r11 in pm/V.
project = json.loads(r'''${literal}''')
result = calculate(project=project, solve=True)
for label, value in result["metrics"]:
    print(label, value)

output = Path("optifem-fields.csv")
with output.open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["x_um", "y_um", *[field["name"] + " (" + field["unit"] + ")" for field in result["fields"]]])
    for index, cell in enumerate(result["cells"]):
        center = [sum(result["points"][node][axis] for node in cell) / 3 for axis in (0, 1)]
        writer.writerow([*center, *[field["values"][index] for field in result["fields"]]])
print(output.resolve())
`,
    p.name + ".py",
  );
}
export function useStudies() {
  const [runs, set] = useState<Reference[]>([]),
    [jobs, queue] = useState<Project[]>([]),
    [stage, status] = useState(""),
    [logs, write] = useState<string[]>([]);
  const seq = useRef(0),
    working = useRef<AbortController | null>(null);
  function log(msg: string) {
    write((prev) => [new Date().toLocaleTimeString() + "  " + msg, ...prev].slice(0, 200));
  }
  function record(project: Project, data: Result) {
    const entry = { project, data, run: ++seq.current };
    set((prev) => [entry, ...prev]);
    log("Run " + entry.run + " · " + project.name + " · " + data.seconds.toFixed(3) + " s");
    return entry.run;
  }
  useEffect(
    () => () => {
      working.current?.abort();
      working.current = null;
    },
    [],
  );
  async function start() {
    if (working.current) return;
    const batch = jobs.slice();
    const controller = new AbortController();
    working.current = controller;
    for (const [i, p] of batch.entries()) {
      if (controller.signal.aborted) break;
      queue((items) => items.slice(1));
      const report = (s: string) => {
        status(i + 1 + " / " + batch.length + " · " + s);
        log(p.name + " · " + s);
      };
      report("Starting");
      try {
        const data = await run(p, "solve", controller.signal, report);
        if (!controller.signal.aborted) record(p, data);
      } catch (e) {
        log((e as Error).message);
      }
    }
    working.current = null;
    status("");
  }
  return { runs, set, record, jobs, queue, stage, start, stop: () => working.current?.abort(), log, logs };
}
export const panels = ["Runs", "Queue", "Diagnostics", "Console", "Undo history"];
export function Dock({
  tab,
  open,
  studies,
  p,
  data,
  restore,
  reference,
  undo,
  rewind,
  progress,
}: {
  tab: string;
  open: (s: string) => void;
  studies: ReturnType<typeof useStudies>;
  p: Project;
  data: Result | null;
  restore: (r: Reference) => void;
  reference: (r: Reference) => void;
  undo: Project[];
  rewind: (i: number) => void;
  progress: string;
}) {
  const { runs, set, queue, jobs, stage, start, stop, logs } = studies;
  const [height, size] = useState(Number(localStorage.getItem("console-height")) || 184);
  const residuals = data?.diagnostics?.residuals ?? [];
  const bins = Array(10).fill(0);
  for (const q of data?.quality ?? []) bins[Math.min(9, Math.floor(q * 10))]++;
  const logValues = residuals.map((v) => Math.log10(Math.max(v, 1e-16)));
  const lo = Math.min(...logValues),
    hi = Math.max(...logValues);
  return (
    <div className="console">
      {tab && (
        <div
          className="grab"
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onPointerMove={(e) => {
            if (e.currentTarget.hasPointerCapture(e.pointerId)) {
              const h = Math.max(100, Math.min(innerHeight * 0.48, innerHeight - e.clientY - 72));
              size(h);
              localStorage.setItem("console-height", String(h));
            }
          }}
        />
      )}
      <div className="row">
        {panels.map((k) => (
          <button key={k} className={tab === k ? "active" : ""} onClick={() => open(tab === k ? "" : k)}>
            {k}
            {k === "Runs" ? " " + runs.length : k === "Queue" ? " " + jobs.length : ""}
          </button>
        ))}
        <small>{stage || progress}</small>
      </div>
      {tab && (
        <div className="report" style={{ height }}>
          {tab === "Runs" && (
            <>
              <div className="row">
                <button
                  onClick={() => {
                    queue((v) => [...v, structuredClone(p)]);
                    open("Queue");
                  }}
                >
                  Queue configuration
                </button>
                <button disabled={!runs.length} onClick={() => download(JSON.stringify(runs), "optifem-runs.json")}>
                  <Download />
                  Study archive
                </button>
              </div>
              <table>
                <thead>
                  <tr>
                    {["Run", "Project", "λ (nm)", "Triangles", "First observable", "Time", "Actions"].map((k) => (
                      <th key={k}>{k}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {runs.map((r) => (
                    <tr key={r.run}>
                      <td>{r.run}</td>
                      <td>{r.project.name}</td>
                      <td>{r.project.physics.optical ? r.project.study.wavelength : "—"}</td>
                      <td>{r.data.cells.length}</td>
                      <td>
                        {r.data.observables[0]?.[0]} {numeric(r.data.observables[0]?.[1] ?? 0, 8)}
                      </td>
                      <td>{r.data.seconds.toFixed(2)} s</td>
                      <td className="row">
                        <button onClick={() => restore(r)}>Restore</button>
                        <button onClick={() => reference(r)}>Reference</button>
                        <button onClick={() => queue((v) => [...v, r.project])}>Queue</button>
                        <button title="Remove run" onClick={() => set((v) => v.filter((x) => x !== r))}>
                          <X />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          {tab === "Queue" && (
            <>
              <div className="row">
                <button onClick={() => queue((v) => [...v, structuredClone(p)])}>+ Add current model</button>
                {stage ? (
                  <button onClick={stop}>
                    <Square />
                    Stop queue
                  </button>
                ) : (
                  <button className="primary" disabled={!jobs.length} onClick={start}>
                    <Play />
                    Start queue
                  </button>
                )}
                <small>Snapshots run in sequence. Results appear in Runs.</small>
              </div>
              {jobs.map((j, i) => (
                <div className="row" key={i}>
                  {i + 1} · {j.name} · {j.study.wavelength} nm · Resolution {j.study.res}
                  <button disabled={!!stage} onClick={() => queue((v) => v.filter((_, k) => k !== i))}>
                    <X />
                  </button>
                </div>
              ))}
            </>
          )}
          {tab === "Diagnostics" &&
            (data ? (
              <div className="diagnose">
                <section>
                  {data.cells.length} triangles · {data.points.length} nodes
                  <p>
                    {data.diagnostics?.unknowns ?? "—"} optical unknowns · {data.seconds.toFixed(3)} s
                  </p>
                  <p>
                    {data.peakBytes
                      ? (data.peakBytes / 1048576).toFixed(1) + " MiB peak worker RSS"
                      : "Peak worker RSS unavailable"}
                  </p>
                  {Math.min(...data.quality) < 0.05 && (
                    <p className="warn">Thin triangles · Check narrow gaps or refine the mesh.</p>
                  )}
                </section>
                <section>
                  Triangle quality · minimum {numeric(Math.min(...data.quality), 4)}
                  <div className="bins">
                    {bins.map((n, i) => (
                      <span
                        key={i}
                        style={{ height: Math.max(1, (n / Math.max(...bins)) * 68) }}
                        title={i / 10 + "–" + (i + 1) / 10 + " · " + n + " cells"}
                      />
                    ))}
                  </div>
                  <div className="spread">
                    0 <span>1</span>
                  </div>
                </section>
                {residuals.length > 0 && (
                  <section>
                    Maximum relative residual · log₁₀
                    <svg viewBox="0 0 280 84">
                      <polyline
                        stroke="var(--blue)"
                        fill="none"
                        strokeWidth="2"
                        points={logValues
                          .map((v, i) =>
                            [3 + (274 * i) / Math.max(1, residuals.length - 1), 5 + (74 * (hi - v)) / (hi - lo || 1)].join(","),
                          )
                          .join(" ")}
                      />
                    </svg>
                    {residuals.length === 1 ? "Final only" : residuals.length + " iterations"} · {numeric(residuals.at(-1)!)}
                  </section>
                )}
              </div>
            ) : (
              <p>Generate a mesh or solve to inspect diagnostics.</p>
            ))}
          {tab === "Console" && <pre>{[progress, ...logs].filter(Boolean).join("\n") || "Ready"}</pre>}
          {tab === "Undo history" &&
            (!undo.length ? (
              <p>No edits yet.</p>
            ) : (
              undo
                .map((d, i) => (
                  <button key={i} onClick={() => rewind(i)}>
                    {i + 1} · {d.name} · {d.items.length} regions · {d.study.wavelength} nm · Restore
                  </button>
                ))
                .reverse()
            ))}
        </div>
      )}
    </div>
  );
}
