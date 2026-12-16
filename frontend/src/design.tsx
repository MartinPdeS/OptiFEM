import { useState } from "react";
import { Project, Material, numeric } from "./model";
import { expressions, indexAt, resolve, solids } from "./parameters";
import { NumberBox } from "./controls";
import { Star, Trash2 } from "lucide-react";

export function Parameters({ p, apply }: { p: Project; apply: (v: Project) => void }) {
  const [draft, set] = useState(() => structuredClone(p));
  const [error, warn] = useState("");
  let vars: [string, [number, number]][] = [];
  let issue = "";
  try {
    vars = [...expressions(draft.parameters ?? "").vars];
    resolve(structuredClone(draft));
  } catch (e) {
    issue = (e as Error).message;
  }
  return (
    <div className="settings">
      <p>Define values in order. Units include nm, µm, mm and m.</p>
      <textarea
        aria-label="Parameters"
        maxLength={4096}
        rows={5}
        value={draft.parameters ?? ""}
        onChange={(e) => set({ ...draft, parameters: e.target.value })}
        placeholder={"width = 500 nm\ngap = 150 nm\npitch = width + gap"}
      />
      {vars.map(([key, [v, d]]) => (
        <div key={key} className="metric">
          {key}
          <b>
            {numeric(v, 8)} {d === 1 ? "µm" : d ? "µm^" + d : ""}
          </b>
        </div>
      ))}
      <div className="bindings">
        {draft.items.map((s, i) => (
          <fieldset key={i}>
            <legend>{s.name}</legend>
            {(["x", "y", "w", "h"] as const).map((k) =>
              s.kind === "circle" && k === "h" ? null : (
                <label key={k}>
                  {{ x: "Center x", y: "Center y", w: s.kind === "circle" ? "Diameter" : "Width", h: "Height" }[k]}
                  <input
                    aria-label={s.name + " " + k}
                    maxLength={100}
                    value={s.bind?.[k] ?? ""}
                    placeholder={numeric(s[k], 10) + " µm"}
                    onChange={(e) => {
                      const next = structuredClone(draft);
                      next.items[i].bind = { ...s.bind, [k]: e.target.value };
                      set(next);
                    }}
                  />
                </label>
              ),
            )}
          </fieldset>
        ))}
      </div>
      <p>{issue || error || "Try -pitch / 2. Clear a binding to unlock the dimension."}</p>
      <button
        className="primary"
        disabled={!!issue}
        onClick={() => {
          try {
            apply(resolve(structuredClone(draft)));
          } catch (e) {
            warn((e as Error).message);
          }
        }}
      >
        Apply parameters
      </button>
    </div>
  );
}

export function Materials({ p, targets, apply }: { p: Project; targets: number[]; apply: (m: Material) => void }) {
  const from = targets[0] === -1 ? p.bg : p.items[targets[0]].mat;
  const [m, set] = useState<Material>(structuredClone(from)),
    [q, search] = useState(""),
    [name, title] = useState(""),
    [error, warn] = useState("");
  const [custom, refresh] = useState<Record<string, Material>>(() => JSON.parse(localStorage.getItem("user-materials") || "{}"));
  const [stars, star] = useState<string[]>(() => JSON.parse(localStorage.getItem("stars") || "[]"));
  const [recent] = useState<string[]>(() => JSON.parse(localStorage.getItem("recent-media") || "[]"));
  const entries = [...Object.keys(solids), "Air", "Water", "Lithium niobate · extraordinary", "Polymer", ...Object.keys(custom)];
  const score = (k: string) => (stars.includes(k) ? 10 : 0) + (recent.includes(k) ? 5 - recent.indexOf(k) : 0);
  const model = m.model ? solids[m.model] : null;
  const nm = p.study.wavelength;
  const invalid = model && (nm < model[1] || nm > model[2]);
  const curve = model
    ? Array.from({ length: 101 }, (_, i) => indexAt(m.model!, model[1] + ((model[2] - model[1]) * i) / 100))
    : [];
  const lo = Math.min(...curve),
    hi = Math.max(...curve);
  const store = (key: string, value: unknown) => localStorage.setItem(key, JSON.stringify(value));
  return (
    <div className="media-browser">
      <section>
        <input
          type="search"
          placeholder="Search materials"
          aria-label="Search materials"
          value={q}
          onChange={(e) => search(e.target.value)}
        />
        {entries
          .filter((k) => ((solids[k]?.[0] || "") + " " + k).toLowerCase().includes(q.toLowerCase()))
          .sort((a, b) => score(b) - score(a))
          .map((k) => (
            <div key={k} className="material-row">
              <button
                className={name === k ? "active" : ""}
                onClick={() => {
                  title(k);
                  warn("");
                  if (custom[k]) {
                    set(structuredClone(custom[k]));
                    return;
                  }
                  const { model, tensor, loss, ...base } = m;
                  set(
                    solids[k]
                      ? { ...base, model: k, n: nm < solids[k][1] || nm > solids[k][2] ? 1 : indexAt(k, nm) }
                      : {
                          ...base,
                          n: (
                            { Air: 1, Water: 1.318, "Lithium niobate · extraordinary": 2.14, Polymer: 1.5 } as Record<
                              string,
                              number
                            >
                          )[k],
                        },
                  );
                }}
              >
                {solids[k]?.[0] ?? k}
                {recent.includes(k) && <small>Recent</small>}
              </button>
              <button
                title="Favorite"
                aria-pressed={stars.includes(k)}
                onClick={() => {
                  const s = stars.includes(k) ? stars.filter((n) => n !== k) : [...stars, k];
                  star(s);
                  store("stars", s);
                }}
              >
                <Star />
              </button>
              {custom[k] && (
                <button
                  title="Delete material"
                  onClick={() => {
                    const copy = { ...custom };
                    delete copy[k];
                    refresh(copy);
                    store("user-materials", copy);
                  }}
                >
                  <Trash2 />
                </button>
              )}
            </div>
          ))}
      </section>
      <section>
        <h3>{targets.map((i) => p.items[i]?.name ?? "Background").join(", ")}</h3>
        {model ? (
          <>
            <div className="spread">
              <b>{model[0]} · Sellmeier</b>
              <a href={"https://refractiveindex.info/?shelf=main&book=" + model[5]} target="_blank" rel="noreferrer">
                Source ↗
              </a>
            </div>
            <div className="plot">
              <small>n {numeric(hi)}</small>
              <svg viewBox="0 0 320 80">
                <polyline
                  fill="none"
                  stroke="var(--blue)"
                  strokeWidth="2"
                  points={curve.map((v, i) => [i * 3.2, 77 - (74 * (v - lo)) / (hi - lo)].join(",")).join(" ")}
                />
              </svg>
              <small>n {numeric(lo)}</small>
            </div>
            <p>
              {model[1]}–{model[2]} nm ·{" "}
              {invalid ? "Outside validity range" : "n = " + numeric(indexAt(m.model!, nm), 8) + " at " + nm + " nm"}
            </p>
            <button
              onClick={() => {
                const { model, ...rest } = m;
                set(rest);
              }}
            >
              Use constant index
            </button>
          </>
        ) : (
          <>
            <NumberBox label="Index n" value={m.n} min={0.0001} onChange={(n) => set({ ...m, n })} />
            <p>Constant presets are illustrative near 1550 nm. For tensors, n sets the automatic solver target.</p>
          </>
        )}
        {!m.tensor && <NumberBox label="Extinction κ" min={0} value={m.loss ?? 0} onChange={(loss) => set({ ...m, loss })} />}
        <button
          onClick={() => {
            const { tensor, model, loss, ...base } = m;
            set(tensor ? base : { ...base, tensor: [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? m.n ** 2 : 0))) });
          }}
        >
          {m.tensor ? "Use scalar index" : "Edit relative permittivity tensor"}
        </button>
        {m.tensor && (
          <div className="matrix">
            {m.tensor.map((row, i) =>
              row.map((v, j) => (
                <input
                  type="number"
                  step="any"
                  key={name + (3 * i + j)}
                  aria-label={"ε" + i + j}
                  defaultValue={i > j ? undefined : v}
                  disabled={i > j}
                  value={i > j ? v : undefined}
                  onBlur={(e) => {
                    const tensor = structuredClone(m.tensor!);
                    tensor[i][j] = tensor[j][i] = +e.target.value;
                    set({ ...m, tensor });
                  }}
                />
              )),
            )}
          </div>
        )}
        <p>Optical presets keep your other coefficients. Applying assigns every displayed value.</p>
        {(
          [
            ["k", "Thermal k", "W/m/K"],
            ["sigma", "Conductivity", "S/m"],
            ["eps", "Static permittivity", "εᵣ"],
            ["dn", "dn/dT", "1/K"],
            ["r", "Pockels r₁₁", "pm/V"],
            ["q", "Heat source", "W/m³"],
          ] as const
        ).map(([k, label, unit]) => (
          <NumberBox key={k} label={label} unit={unit} value={m[k]} onChange={(v) => set({ ...m, [k]: v })} />
        ))}
        <div className="spread">
          <button
            onClick={() => {
              const n = prompt("Name this material")?.trim();
              if (!n || entries.includes(n) || n in Object.prototype) return;
              const next = { ...custom, [n]: m };
              refresh(next);
              store("user-materials", next);
              title(n);
            }}
          >
            Save custom
          </button>
          <button
            className="primary"
            disabled={!!invalid}
            onClick={() => {
              if (name) store("recent-media", [name, ...recent.filter((k) => k !== name)].slice(0, 4));
              apply(m);
            }}
          >
            Apply material
          </button>
        </div>
        {error}
      </section>
    </div>
  );
}

export function ArrayTool({ p, ids, apply }: { p: Project; ids: number[]; apply: (p: Project) => void }) {
  const [cols, c] = useState(2),
    [rows, r] = useState(1),
    [dx, x] = useState(p.items[ids[0]].w * 1.25),
    [dy, y] = useState(p.items[ids[0]].h * 1.25),
    [radial, toggle] = useState(false);
  const next = structuredClone(p);
  for (let i = 1; i < cols * (radial ? 1 : rows) && next.items.length <= 24; i++)
    for (const id of ids) {
      const s = structuredClone(p.items[id]),
        angle = (2 * Math.PI * i) / cols;
      if (radial) {
        const a = s.x - dx,
          b = s.y - dy;
        s.x = dx + a * Math.cos(angle) - b * Math.sin(angle);
        s.y = dy + a * Math.sin(angle) + b * Math.cos(angle);
      } else {
        s.x += (i % cols) * dx;
        s.y += Math.floor(i / cols) * dy;
      }
      delete s.bind;
      delete s.group;
      s.name = (s.name + " " + (i + 1)).slice(0, 40);
      next.items.push(s);
    }
  const invalid =
    next.items.length > 24 ||
    next.items.some((s) => 2 * Math.abs(s.x) + s.w > p.w + 1e-10 || 2 * Math.abs(s.y) + s.h > p.h + 1e-10);
  return (
    <div className="group">
      <div className="row">
        <button className={!radial ? "active" : ""} onClick={() => toggle(false)}>
          Rectangular
        </button>
        <button className={radial ? "active" : ""} onClick={() => toggle(true)}>
          Circular
        </button>
      </div>
      <NumberBox label={radial ? "Instances" : "Columns"} integer min={1} max={24} value={cols} onChange={c} />
      {!radial && <NumberBox label="Rows" integer min={1} max={24} value={rows} onChange={r} />}
      <NumberBox label={radial ? "Pivot x" : "Pitch x"} unit="µm" value={dx} onChange={x} />
      <NumberBox label={radial ? "Pivot y" : "Pitch y"} unit="µm" value={dy} onChange={y} />
      <svg className="array-preview" viewBox={[-p.w / 2, -p.h / 2, p.w, p.h].join(" ")}>
        {next.items.map((s, i) => (
          <rect
            key={i}
            x={s.x - s.w / 2}
            y={-s.y - s.h / 2}
            width={s.w}
            height={s.h}
            fill={i < p.items.length ? "var(--axis)" : "var(--blue)"}
          />
        ))}
      </svg>
      <p>
        {invalid
          ? "Fit up to 24 regions within the domain."
          : "Bounding boxes · Copies keep orientation and use fixed dimensions."}
      </p>
      <button className="primary" disabled={invalid || next.items.length === p.items.length} onClick={() => apply(next)}>
        Create array
      </button>
    </div>
  );
}
