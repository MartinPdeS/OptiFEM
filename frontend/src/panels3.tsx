import { useState, useMemo } from "react";
import { Plus, Trash2, ArrowRight, Check, AlertTriangle, Copy } from "lucide-react";
import { NumberBox, Choice, Group } from "./controls";
import { Volume, Medium, Contact, VolumeResult, Vec, Scalar, physics } from "./solid";
import { indexAt, solids } from "./parameters";
import {
  assign,
  prepare,
  exterior,
  boundary,
  contactNames,
  contacts,
  faces,
  Issue,
  materialId,
  Run,
  meshSeries,
  convergenceRows,
  peakLabel,
  rescaleGrid,
  wavelengthGrid,
  scatteringCheck,
} from "./project3";
import { color, numeric, download } from "./model";
import { interpolate, DisplayField } from "./tetra";
export type Edit = (change: (p: Volume) => void, id?: number) => void;
type Common = { p: Volume; edit: Edit; selected: number; select: (i: number) => void };
const labels: Record<keyof Medium, [string, string]> = {
  n: ["Refractive index", ""],
  loss: ["Extinction κ", ""],
  eps: ["Relative ε", ""],
  sigma: ["Electrical σ", "S/m"],
  k: ["Thermal k", "W/m K"],
  q: ["Heat source", "W/m³"],
};
export function Assignment({ p, selected, edit }: Omit<Common, "select">) {
  const entry = p.media!.find((m) => m.id === materialId(p, selected))!;
  const optical = entry.model && Object.hasOwn(solids, entry.model) ? solids[entry.model] : null;
  const availableModels =
    p.physics === "wave" || p.physics === "scattering"
      ? Object.entries(solids).filter(([id]) => !p.media!.some((m) => m.model === id))
      : [];
  const fields: (keyof Medium)[] =
    p.physics === "wave" || p.physics === "scattering"
      ? ["n", "loss"]
      : p.physics === "joule"
        ? ["sigma", "k"]
        : p.physics === "heat"
          ? ["k"]
          : p.physics === "static"
            ? ["eps"]
            : ["sigma"];
  return (
    <Group name="Properties">
      <Choice
        label="Material"
        value={entry.custom ? "" : entry.id}
        choices={{
          "": "Custom values",
          ...Object.fromEntries(p.media!.filter((m) => !m.custom).map((m) => [m.id, m.name])),
          ...Object.fromEntries(availableModels.map(([id, m]) => ["model:" + id, m[0] + " · n(λ)"])),
        }}
        onChange={(id) =>
          edit((d) => {
            const model = availableModels.find(([key]) => "model:" + key === id);
            if (!model) return assign(d, selected, id);
            const key = crypto.randomUUID();
            d.media!.push({ id: key, name: model[1][0], model: model[0], mat: { ...entry.mat, q: 0 } });
            assign(d, selected, key);
          })
        }
      />
      <fieldset className="material-values" disabled={!entry.custom}>
        {fields.map((k) =>
          k === "n" && optical && (p.wavelength * 1000 < optical[1] || p.wavelength * 1000 > optical[2]) ? (
            <p className="warn" key={k}>
              Index unavailable at {p.wavelength} µm.
            </p>
          ) : (
            <NumberBox
              key={k}
              label={labels[k][0]}
              unit={labels[k][1]}
              min={k === "loss" ? 0 : 1e-12}
              value={entry.custom ? entry.mat[k] : +entry.mat[k].toPrecision(8)}
              onChange={(v) =>
                edit((d) => {
                  d.media!.find((m) => m.id === entry.id)!.mat[k] = v;
                })
              }
            />
          ),
        )}
      </fieldset>
      {entry.model && (p.physics === "wave" || p.physics === "scattering") && (
        <p>Dispersion sets n only. Check κ in Materials.</p>
      )}
    </Group>
  );
}
export function Materials3({ p, selected, select, edit }: Common) {
  const [chosen, pick] = useState(materialId(p, selected));
  const [query, filter] = useState("");
  const items = [-1, ...p.items.flatMap((s, i) => (s.op === "layer" ? [i] : []))];
  const id = chosen && p.media!.some((m) => m.id === chosen) ? chosen : materialId(p, selected);
  const entry = p.media!.find((m) => m.id === id)!;
  const assigned = items.filter((i) => materialId(p, i) === entry.id);
  function add(copy: boolean) {
    if (p.media!.length >= 100) return;
    const id = crypto.randomUUID();
    edit((d) => {
      d.media!.push({
        ...structuredClone(entry),
        custom: undefined,
        id,
        name: copy ? entry.name + " copy" : "Material " + (p.media!.length + 1),
        model: copy ? entry.model : undefined,
      });
      if (!copy) assign(d, selected, id);
    });
    pick(id);
  }
  const model = entry.model && Object.hasOwn(solids, entry.model) ? solids[entry.model] : null;
  const curve = model
    ? Array.from({ length: 80 }, (_, i) => indexAt(entry.model!, model[1] + ((model[2] - model[1]) * i) / 79))
    : [];
  return (
    <>
      <div className="spread">
        <b>Project materials</b>
        <button title="New material for selection" onClick={() => add(false)}>
          <Plus />
        </button>
      </div>
      <input
        type="search"
        placeholder="Find material"
        aria-label="Find material"
        value={query}
        onChange={(e) => filter(e.target.value)}
      />
      <div className="rows3">
        {p.media!.map((m, j) => {
          if (!m.name.toLowerCase().includes(query.toLowerCase())) return null;
          const matches = items.filter((i) => materialId(p, i) === m.id);
          return (
            <button
              key={m.id}
              aria-pressed={entry === m}
              onClick={() => {
                pick(m.id);
                if (matches.length) select(matches[0]);
              }}
            >
              <i style={{ background: color(j * 2) }} />
              {m.name}
              <small>{matches.length}</small>
            </button>
          );
        })}
      </div>
      <Group name="Definition">
        <div className="row">
          <input
            aria-label="Material name"
            key={entry.id + entry.name}
            defaultValue={entry.name}
            maxLength={45}
            onBlur={(e) => {
              const name = e.target.value.trim();
              if (name && name !== entry.name)
                edit((d) => {
                  const material = d.media!.find((m) => m.id === entry.id)!;
                  material.name = name;
                  delete material.custom;
                });
            }}
          />
          <button title="Duplicate material" onClick={() => add(true)}>
            <Copy />
          </button>
          <button
            title="Remove unused material"
            disabled={!!assigned.length}
            onClick={() => edit((d) => (d.media = d.media!.filter((m) => m.id !== entry.id)))}
          >
            <Trash2 />
          </button>
        </div>
        <Choice
          label="Optical model"
          value={entry.model ?? ""}
          choices={{ "": "Constant n", ...Object.fromEntries(Object.entries(solids).map(([k, v]) => [k, v[0]])) }}
          onChange={(v) => edit((d) => (d.media!.find((m) => m.id === entry.id)!.model = v || undefined))}
        />
        {model && (
          <>
            <svg viewBox="0 0 240 52" className="spark">
              <polyline
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                points={curve
                  .map((v, i) =>
                    [i * 3, 48 - (44 * (v - Math.min(...curve))) / (Math.max(...curve) - Math.min(...curve))].join(","),
                  )
                  .join(" ")}
              />
            </svg>
            <p>
              {model[1]}–{model[2]} nm ·{" "}
              {p.wavelength * 1000 >= model[1] && p.wavelength * 1000 <= model[2]
                ? "n = " + numeric(entry.mat.n, 6) + " at " + p.wavelength + " µm"
                : "Wavelength out of range"}
            </p>
          </>
        )}
        {model && <p>Dispersion updates the real index only.</p>}
        {(["n", "loss", "eps", "sigma", "k"] as const).map((k) =>
          model && k === "n" ? null : (
            <NumberBox
              key={k}
              label={labels[k][0]}
              unit={labels[k][1]}
              min={k === "loss" ? 0 : 1e-12}
              value={entry.mat[k]}
              onChange={(v) => edit((d) => (d.media!.find((m) => m.id === entry.id)!.mat[k] = v))}
            />
          ),
        )}
      </Group>
      <Group name="Assignments">
        {items.map((i) => (
          <label key={i}>
            {p.items[i]?.name ?? "Domain background"}
            <input
              type="checkbox"
              checked={assigned.includes(i)}
              onChange={(e) => {
                const checked = e.target.checked;
                edit((d) => {
                  if (checked) assign(d, i, entry.id);
                  else {
                    const id = crypto.randomUUID();
                    d.media!.push({ ...structuredClone(entry), custom: undefined, id, name: entry.name + " copy" });
                    assign(d, i, id);
                  }
                });
              }}
            />
          </label>
        ))}
        <p>Uncheck to make an independent copy.</p>
      </Group>
    </>
  );
}
export function Boundaries({
  p,
  r,
  edit,
  contact,
  pick,
  scope,
  setScope,
  single,
  toggle,
}: {
  p: Volume;
  r: VolumeResult | null;
  edit: Edit;
  contact: Contact;
  pick: (key: Contact) => void;
  scope: number;
  setScope: (n: number) => void;
  single: boolean;
  toggle: (v: boolean) => void;
}) {
  const layers = p.items.filter((s) => s.op === "layer");
  const value = boundary(p, contact);
  return (
    <>
      <Group name="Boundary conditions">
        {contacts(p).map((k) => {
          const b = boundary(p, k);
          return (
            <button className="bc3" key={k} aria-pressed={contact === k} onClick={() => pick(k)}>
              <i style={{ background: { terminal: "#faa954", ground: "#44cbbc", sink: "#599eff" }[k] }} />
              {contactNames[k]}
              <small>
                {typeof b === "string"
                  ? faces[b as keyof typeof faces]
                  : b.meshId === r?.meshId
                    ? b.faces.length + " triangles"
                    : "Reselect"}
              </small>
            </button>
          );
        })}
        <Choice
          label="Pick on"
          value={String(scope)}
          choices={{ "-1": "Domain planes", 0: "Outer mesh", ...Object.fromEntries(layers.map((s, i) => [i + 1, s.name])) }}
          onChange={(v) => setScope(+v)}
        />
        {scope >= 0 && (
          <Choice
            label="Selection"
            choices={{ plane: "Coplanar", single: "Triangle" }}
            value={single ? "single" : "plane"}
            onChange={(v) => toggle(v === "single")}
          />
        )}
        <p>
          {scope < 0
            ? "Click a domain face to assign " + contactNames[contact].toLowerCase() + "."
            : "Select fitted faces. Shift-click to add or remove. Remeshing requires reselection."}
        </p>
        <Choice
          label={contactNames[contact]}
          value={typeof value === "string" ? value : "patch"}
          choices={typeof value === "string" ? faces : { patch: "Mesh selection", ...faces }}
          onChange={(v) => {
            if (v !== "patch") edit((d) => ((d.contacts ??= {})[contact] = v));
          }}
        />
        {p.contacts && Object.keys(p.contacts).length > 0 && (
          <button onClick={() => edit((d) => delete d.contacts)}>Reset assignments</button>
        )}
      </Group>
      {p.physics === "joule" && (
        <Group name="Coupling">
          <div className="coupling3">
            DC current <ArrowRight /> Joule heat <ArrowRight /> Thermal
          </div>
        </Group>
      )}
      {contacts(p).includes("sink") && (
        <Group name="Heat generation">
          {[-1, ...p.items.flatMap((s, i) => (s.op === "layer" ? [i] : []))].map((i) => (
            <NumberBox
              key={i}
              label={p.items[i]?.name ?? "Background"}
              value={(p.items[i]?.mat ?? p.bg).q}
              unit="W/m³"
              onChange={(v) => edit((d) => ((d.items[i]?.mat ?? d.bg).q = v))}
            />
          ))}
        </Group>
      )}
    </>
  );
}
export function Sizing({ p, edit, targets }: Pick<Common, "p" | "edit"> & { targets?: number[] }) {
  const maxIntervals = p.physics === "scattering" ? 2147483647 : 48;
  const steps = p.order === 2 ? [3, 4, 5] : [5, 6.5, 8];
  const grids: Vec[] =
    p.physics === "scattering"
      ? steps.map((n) => wavelengthGrid(p, n))
      : p.physics === "wave"
        ? [
            [3, 3, 12],
            [5, 5, 20],
            [6, 6, 28],
          ]
        : [
            [8, 6, 6],
            [16, 12, 10],
            [24, 18, 14],
          ];
  const spacing = Math.max(...p.size.map((v, i) => v / p.grid[i]));
  return (
    <>
      <div className="segments3">
        {["Coarse", "Normal", "Fine"].map((name, i) => (
          <button
            key={name}
            aria-pressed={p.physics === "scattering" ? p.waveSteps === steps[i] : p.grid.every((n, k) => grids[i][k] === n)}
            onClick={() =>
              edit((d) => {
                rescaleGrid(d, grids[i]);
                if (d.physics === "scattering") d.waveSteps = steps[i];
              })
            }
          >
            {name}
          </button>
        ))}
      </div>
      {p.physics === "scattering" && (
        <>
          <NumberBox
            label="Steps / host λ"
            min={2}
            max={24}
            value={p.waveSteps ?? +(p.wavelength / (p.bg.n * spacing)).toPrecision(4)}
            onChange={(v) => edit((d) => (d.waveSteps = v))}
          />
          <p>
            {p.waveSteps ? "Tracks wavelength and background index." : "Manual grid."} Zero local spacing adapts to curvature and
            material wavelength.
          </p>
        </>
      )}
      <NumberBox
        label="Target spacing"
        unit="µm"
        min={Math.max(...p.size) / maxIntervals}
        value={+spacing.toPrecision(6)}
        onChange={(v) =>
          edit((d) => rescaleGrid(d, d.size.map((s) => Math.min(maxIntervals, Math.max(2, Math.ceil(s / v - 1e-6)))) as Vec))
        }
      />
      {(p.physics === "wave" || p.physics === "scattering") && (
        <p>
          {numeric(p.wavelength / Math.max(p.bg.n, ...p.items.map((s) => s.mat.n)) / spacing, 3)} base steps per shortest
          wavelength
        </p>
      )}
      {p.items.length > 0 && (
        <Group name="Local refinement">
          {p.items.map((s, i) => (
            <NumberBox
              key={i}
              label={s.name}
              unit="µm"
              value={s.meshSize ?? 0}
              min={0}
              onChange={(v) => edit((d) => (d.items[i].meshSize = v), i)}
            />
          ))}
          {p.items.map((s, i) =>
            !s.meshSize && targets?.[i] ? (
              <p key={i}>
                {s.name} · auto {numeric(targets[i], 4)} µm
              </p>
            ) : null,
          )}
          <p>Zero uses automatic sizing. Presets scale local spacing too.</p>
        </Group>
      )}
    </>
  );
}
export type StudyKind = "single" | "sweep" | "convergence" | "sensitivity" | "pml";
export type Series = { kind: StudyKind; key: string; start: number; end: number; count: number };
export function parameters(p: Volume) {
  const values: Record<string, [number, string]> = {};
  if (p.physics === "wave" || p.physics === "scattering") values.wavelength = [p.wavelength, "µm"];
  if (contacts(p).includes("terminal")) values.voltage = [p.voltage, "V"];
  if (contacts(p).includes("sink")) values.temperature = [p.temperature, "K"];
  p.items.forEach((s, i) => (values["size" + i] = [s.size[0], "µm"]));
  return values;
}
export function variants(p: Volume, study: Series) {
  const { kind, key, count, start, end } = study;
  if (kind === "single") return [p];
  const list =
    kind === "pml"
      ? [4, 8, 12, 16]
      : kind === "convergence"
        ? [0.6, 0.8, 1]
        : Array.from(
            { length: kind === "sensitivity" ? 2 : count },
            (_, i) => start + ((end - start) * i) / (kind === "sensitivity" ? 1 : count - 1),
          );
  return list.map((v) => {
    const d = structuredClone(p);
    if (kind === "pml") d.pml = v;
    else if (kind === "convergence") {
      // Hold longitudinal spacing fixed if changing it would also change PML thickness.
      if (v !== 1)
        rescaleGrid(
          d,
          p.grid.map((n, i) => (i === 2 && p.physics === "wave" && p.pml ? n : Math.max(2, Math.round(n * v)))) as Vec,
        );
    } else if (key.startsWith("size")) {
      const s = d.items[+key.slice(4)];
      s.size[0] = v;
      if (s.kind === "cylinder" || s.kind === "sphere") s.size[1] = v;
      if (s.kind === "sphere") s.size[2] = v;
    } else if (key === "wavelength" || key === "voltage" || key === "temperature") d[key] = v;
    return prepare(d);
  });
}

export function ResourcePanel({ p, edit, mesh }: { p: Volume; edit: Edit; mesh: VolumeResult | null }) {
  const stats = mesh?.resources;
  const bricks = p.grid.reduce((v, n) => v * (n + 2 * (p.shell ?? 2)), 1);
  return (
    <Group name="Solve estimate">
      <div className="metric">
        Base cells · incl. PML<b>{bricks.toLocaleString()}</b>
      </div>
      {stats && mesh && (
        <>
          <div className="metric">
            Fitted tetrahedra<b>{mesh.quality.total.toLocaleString()}</b>
          </div>
          <div className="metric">
            Free DOFs · {stats.method}
            <b>{stats.unknowns.toLocaleString()}</b>
          </div>
          <div className="metric">
            Peak / budget
            <b>
              {stats.peakMiB.toLocaleString()} / {stats.budgetMiB.toLocaleString()} MiB
            </b>
          </div>
          <div className="memory-track">
            <span
              style={{
                width: Math.min(100, (100 * stats.peakMiB) / Math.max(stats.budgetMiB, 1)) + "%",
                background: stats.peakMiB > stats.budgetMiB ? "#e79144" : "var(--accent)",
              }}
            />
          </div>
          <div className="metric">
            Time per solve
            <b>~{stats.seconds < 60 ? Math.max(1, Math.round(stats.seconds)) + " s" : numeric(stats.seconds / 60, 2) + " min"}</b>
          </div>
        </>
      )}
      <details>
        <summary>Resource limits</summary>
        <NumberBox
          label="Available RAM share"
          unit="%"
          min={5}
          max={80}
          value={p.ramPercent ?? 40}
          onChange={(v) => edit((d) => (d.ramPercent = v))}
        />
        <NumberBox
          label="Time budget"
          unit="min"
          min={0}
          max={1440}
          value={p.maxMinutes ?? 0}
          onChange={(v) => edit((d) => (d.maxMinutes = v))}
        />
        {stats && (
          <p>
            {stats.fallback ? "Assumed" : "Available"} RAM {stats.availableMiB.toLocaleString()} MiB ·{" "}
            {stats.fallback ? "fallback" : "at preview"}
          </p>
        )}
        <p>5–80% per job · 40% default. Time budget 0 disables the check. Estimates can vary with hardware and convergence.</p>
      </details>
    </Group>
  );
}
export function Study3({
  pending,
  p,
  issues,
  jump,
  study,
  setStudy,
}: {
  p: Volume;
  pending: boolean;
  issues: Issue[];
  jump: (i: Issue) => void;
  study: Series;
  setStudy: (s: Series) => void;
}) {
  const params = parameters(p);
  const key = study.key in params ? study.key : Object.keys(params)[0];
  function update(k: string, kind: StudyKind) {
    const [v] = params[k];
    const delta = Math.abs(v) * (kind === "sensitivity" ? 0.01 : 0.1) || 0.01;
    setStudy({ ...study, key: k, kind, start: v - delta, end: v + delta });
  }
  return (
    <>
      <b>{physics[p.physics]}</b>
      <Group name="Study setup">
        <Choice
          label="Study type"
          value={study.kind}
          choices={{
            single: "Single solve",
            sweep: "Parameter sweep",
            convergence: "Mesh convergence",
            sensitivity: "Sensitivity",
            ...(p.physics === "wave" ? { pml: "PML sweep" } : {}),
          }}
          onChange={(k) => update(key, k as StudyKind)}
        />
        {["sweep", "sensitivity"].includes(study.kind) && (
          <>
            <Choice
              label="Parameter"
              value={key}
              choices={Object.fromEntries(
                Object.keys(params).map((k) => [k, k.startsWith("size") ? p.items[+k.slice(4)].name + " · size X" : k]),
              )}
              onChange={(k) => update(k, study.kind)}
            />
            <NumberBox
              label="Start"
              unit={params[key][1]}
              value={study.start}
              onChange={(v) => setStudy({ ...study, start: v })}
            />
            <NumberBox label="End" unit={params[key][1]} value={study.end} onChange={(v) => setStudy({ ...study, end: v })} />
            {study.kind === "sweep" && (
              <NumberBox
                label="Samples"
                integer
                min={2}
                max={8}
                value={study.count}
                onChange={(v) => setStudy({ ...study, count: v })}
              />
            )}
          </>
        )}
        {study.kind === "convergence" && (
          <p>
            Compare 60%, 80% and 100% of the current intervals with scaled local spacing.
            {p.physics === "scattering" &&
              " Checks both changes in all three cross sections and final energy mismatch against 3%. PML thickness also varies."}
            {p.physics === "wave" && p.pml > 0 ? " Z stays fixed to preserve PML depth." : ""}
          </p>
        )}
        {study.kind === "pml" && <p>Compare 4, 8, 12 and 16 output layers.</p>}
      </Group>
      {(!pending || issues.length > 0) && (
        <Group name="Model checks">
          {issues.length ? (
            issues.map((v, i) => (
              <button className="issue3" key={i} onClick={() => jump(v)}>
                <AlertTriangle />
                {v.message} <ArrowRight />
              </button>
            ))
          ) : (
            <div className="valid3">
              <Check />
              Model inputs checked
            </div>
          )}
        </Group>
      )}
    </>
  );
}
export function Profile({ points, r, field }: { points: Vec[]; r: VolumeResult; field: DisplayField }) {
  const line = useMemo(() => {
    if (points.length < 2) return [];
    const [a, b] = points.slice(-2);
    const length = Math.hypot(...a.map((v, k) => b[k] - v));
    return Array.from({ length: 101 }, (_, i) => [
      (length * i) / 100,
      interpolate(r, field.values, a.map((v, k) => v + ((b[k] - v) * i) / 100) as Vec, field.corner),
    ]);
  }, [r, field, points]);
  if (!line.length) return null;
  const min = Math.min(...line.map((v) => v[1])),
    max = Math.max(...line.map((v) => v[1]));
  return (
    <Group name="Last two probes">
      <svg viewBox="0 0 244 84" className="spark">
        <polyline
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          points={line.map(([, v], i) => [2 + i * 2.4, 80 - (76 * (v - min)) / (max - min || 1)].join(",")).join(" ")}
        />
      </svg>
      <p>
        {numeric(line.at(-1)![0])} µm · {numeric(min)} – {numeric(max)} {field.unit}
      </p>
      <button
        onClick={() =>
          download(
            "distance_um," + field.name + " (" + field.unit + ")\n" + line.map((row) => row.join(",")).join("\n"),
            "profile.csv",
          )
        }
      >
        Export profile
      </button>
    </Group>
  );
}

export function Integrals({ r, p, field }: { r: VolumeResult; p: Volume; field: Scalar }) {
  const [region, select] = useState(0);
  const total = useMemo(() => {
    let volume = 0,
      area = 0,
      bulk = 0,
      border = 0;
    r.cells.forEach((tet, i) => {
      if (region && r.labels[i] !== region) return;
      volume += r.volumes[i];
      bulk += r.volumes[i] * (field.cellValues?.[i] ?? tet.reduce((v, j) => v + field.values[j] / 4, 0));
    });
    for (const [a, b, c] of exterior(r, region)) {
      const u = r.points[a].map((v, k) => v - r.points[c][k]),
        v = r.points[b].map((x, k) => x - r.points[c][k]);
      const measure = Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2;
      area += measure;
      border += (measure * (field.values[a] + field.values[b] + field.values[c])) / 3;
    }
    return { volume, area, bulk, border };
  }, [region, field, r]);
  return (
    <Group name="Integrals">
      <Choice
        label="Region"
        value={String(region)}
        choices={{ 0: "Domain", ...Object.fromEntries(p.items.filter((s) => s.op === "layer").map((s, i) => [i + 1, s.name])) }}
        onChange={(s) => select(+s)}
      />
      <div className="metric">
        Volume <b>{numeric(total.volume, 6)} µm³</b>
      </div>
      <div className="metric">
        Volume integral{" "}
        <b>
          {numeric(total.bulk * 1e-18, 6)} ({field.unit}) m³
        </b>
      </div>
      <div className="metric">
        Surface area <b>{numeric(total.area, 6)} µm²</b>
      </div>
      <div className="metric">
        Surface integral{" "}
        <b>
          {numeric(total.border * 1e-12, 6)} ({field.unit}) m²
        </b>
      </div>
      <p>Surface uses the interpolated nodal field.</p>
    </Group>
  );
}

export function ProbeInput({ size, add }: { size: Vec; add: (pt: Vec) => void }) {
  const [point, setPoint] = useState<Vec>([0, 0, 0]);
  return (
    <details>
      <summary>Probe coordinates</summary>
      {["X", "Y", "Z"].map((k, i) => (
        <NumberBox
          key={k}
          label={"Probe " + k}
          unit="µm"
          min={-size[i] / 2}
          max={size[i] / 2}
          value={point[i]}
          onChange={(v) => setPoint((pt) => pt.map((x, j) => (j === i ? v : x)) as Vec)}
        />
      ))}
      <button onClick={() => add(point)}>
        <Plus />
        Add probe
      </button>
    </details>
  );
}

export function Convergence({ runs, run }: { runs: Run[]; run: Run }) {
  const series = useMemo(() => meshSeries(runs, run), [runs, run]);
  const [selected, select] = useState("");
  const choices = [
    ...run.data.metrics
      .map(([name]) => name)
      .filter((name) => !name.includes("phase") && !["Free edges", "Min. steps / λ"].includes(name)),
    ...run.data.fields.map(peakLabel),
  ];
  const quantity = choices.includes(selected) ? selected : choices[0];
  const rows = useMemo(() => (series.length > 1 ? convergenceRows(series, quantity) : []), [series, quantity]);
  if (!rows.length) return null;
  const check = run.project.physics === "scattering" ? scatteringCheck(series) : undefined;
  const low = Math.min(...rows.map((r) => r.value)),
    high = Math.max(...rows.map((r) => r.value));
  const first = rows[0],
    last = rows.at(-1)!;
  const plot = rows.map((r) => [
    6 + (228 * (r.count - first.count)) / (last.count - first.count || 1),
    high === low ? 27 : 48 - (42 * (r.value - low)) / (high - low),
  ]);
  return (
    <Group name="Mesh convergence">
      {check && (
        <p className={check.stable ? "" : "warn"}>
          {check.stable ? "Stable within 3%" : "Refinement needed"} · three finest meshes
          <br />
          Largest area changes {check.changes.map((v) => numeric(v, 3) + "%").join(" → ")}
          <br />
          Final energy mismatch {numeric(check.mismatch, 3)}%
        </p>
      )}
      <select aria-label="Convergence quantity" value={quantity} onChange={(event) => select(event.target.value)}>
        {choices.map((q) => (
          <option key={q}>{q}</option>
        ))}
      </select>
      {last.count !== first.count && (
        <svg viewBox="0 0 240 54" className="spark" aria-label={quantity + " by tetrahedron count"}>
          <polyline fill="none" stroke="currentColor" strokeWidth="1.5" points={plot.map((pt) => pt.join(",")).join(" ")} />
          {plot.map(([x, y], i) => (
            <circle key={i} cx={x} cy={y} r={rows[i].id === run.id ? 4 : 2.5} fill="currentColor">
              <title>
                {rows[i].count.toLocaleString()} cells · {numeric(rows[i].value, 7)}
              </title>
            </circle>
          ))}
        </svg>
      )}
      <table className="convergence3">
        <thead>
          <tr>
            <th>Run</th>
            <th>Tets</th>
            <th>Value</th>
            <th>Change</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id} aria-current={r.id === run.id}>
              <td>#{r.id}</td>
              <td>{r.count.toLocaleString()}</td>
              <td title={String(r.value)}>{numeric(r.value, 5)}</td>
              <td title={r.change === undefined ? "" : "Absolute change " + numeric(r.change, 6)}>
                {r.change === undefined
                  ? "—"
                  : r.percent === undefined
                    ? "Δ " + numeric(r.change, 3)
                    : numeric(r.percent, 3) + "%"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>Change from previous row · {quantity.startsWith("Peak") ? "unsmoothed peak" : "solver metric"}</p>
    </Group>
  );
}
