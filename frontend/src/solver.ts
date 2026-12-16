import { resolve } from "./parameters";
import { Project, Result } from "./model";

export function run(
  project: Project,
  action: "solve" | "mesh",
  signal: AbortSignal,
  progress: (stage: string) => void,
): Promise<Result> {
  project = resolve(structuredClone(project));
  return runJob<Result>(project, action, signal, progress);
}

export function runJob<T>(
  project: object,
  action: "solve" | "mesh",
  signal: AbortSignal,
  progress: (stage: string) => void,
): Promise<T> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new Error("Cancelled"));
      return;
    }
    const url = new URL("/api/run", location.href);
    url.protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const socket = new WebSocket(url);
    const cancel = () => {
      socket.close();
      reject(new Error("Cancelled"));
    };
    signal.addEventListener("abort", cancel, { once: true });
    socket.onopen = () => socket.send(JSON.stringify({ action, project }));
    socket.onmessage = (event) => {
      if (signal.aborted) return;
      const msg = JSON.parse(event.data);
      if (msg.stage) progress(msg.stage);
      if (msg.error) reject(new Error(msg.error));
      if (msg.result) resolve(msg.result);
    };
    socket.onclose = () => {
      signal.removeEventListener("abort", cancel);
      reject(new Error("Solver disconnected. Check that OptiFEM is running."));
    };
  });
}
export type Scan = { key: string; unit: string; labels: string[]; rows: number[][] };
export function parameterList(p: Project) {
  const variables: { key: string; unit: string; set: (project: Project, n: number) => void; value: number }[] = [];
  if (p.physics.optical)
    variables.push({ key: "Wavelength", unit: "nm", value: p.study.wavelength, set: (doc, n) => (doc.study.wavelength = n) });
  if (p.physics.electric !== "off")
    p.bc.electric.forEach((bc, i) => {
      if (bc.type === "fixed")
        variables.push({
          key: ["Left", "Right", "Bottom", "Top"][i] + " voltage",
          unit: "V",
          value: bc.value,
          set: (doc, n) => (doc.bc.electric[i].value = n),
        });
    });
  p.items.forEach((s, i) => {
    for (const k of ["w", "h"] as const) {
      if (s.bind?.[k]) continue;
      if (k === "h" && s.kind === "circle") continue;
      variables.push({
        key: i + 1 + " · " + s.name + " " + (s.kind === "circle" ? "diameter" : k === "w" ? "width" : "height"),
        unit: "µm",
        value: s[k],
        set: (doc, n) => {
          doc.items[i][k] = n;
          if (s.kind === "circle") doc.items[i].h = n;
        },
      });
    }
  });
  variables.push({ key: "Domain width", unit: "µm", value: p.w, set: (doc, n) => (doc.w = n) });
  return variables;
}
