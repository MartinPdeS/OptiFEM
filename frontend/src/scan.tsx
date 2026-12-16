import { useState } from "react";
import { Download, Play } from "lucide-react";
import { Project, download, numeric } from "./model";
import { Scan, parameterList } from "./solver";
import { Group, NumberBox } from "./controls";

export function Sweep({
  project,
  busy,
  execute,
  scan,
}: {
  project: Project;
  busy: boolean;
  execute: (key: string, start: number, end: number, count: number) => void;
  scan: Scan | null;
}) {
  const params = parameterList(project);
  const [key, setKey] = useState(params[0].key),
    [start, a] = useState(params[0].value * 0.9),
    [end, b] = useState(params[0].value * 1.1 || 1),
    [count, c] = useState(5),
    [series, setSeries] = useState(0);
  const param = params.find((v) => v.key === key) ?? params[0];
  const metric = scan && series < scan.labels.length ? series : 0;
  const ys = scan?.rows.map((r) => r[metric + 1]) ?? [];
  const low = Math.min(...ys),
    high = Math.max(...ys);
  return (
    <>
      <Group name="Parameter sweep">
        <select
          aria-label="Sweep parameter"
          value={param.key}
          onChange={(e) => {
            const pick = params[e.currentTarget.selectedIndex];
            setKey(pick.key);
            a(pick.value * 0.9);
            b(pick.value * 1.1 || 1);
          }}
        >
          {params.map((x) => (
            <option key={x.key}>{x.key}</option>
          ))}
        </select>
        <NumberBox label="Start" unit={param.unit} value={start} onChange={a} />
        <NumberBox label="Stop" unit={param.unit} value={end} onChange={b} />
        <NumberBox label="Samples" value={count} min={2} max={41} integer onChange={c} />
        <button
          className="primary full"
          disabled={busy || start === end}
          onClick={() => {
            setSeries(0);
            execute(param.key, start, end, count);
          }}
        >
          <Play />
          Run sweep
        </button>
        <p>Each sample solves a copy of the active model. Mode numbers follow solver rank.</p>
      </Group>
      {scan && ys.length > 0 && (
        <Group name={scan.key}>
          <select value={metric} onChange={(e) => setSeries(+e.target.value)}>
            {scan.labels.map((text, i) => (
              <option key={text} value={i}>
                {text}
              </option>
            ))}
          </select>
          <div className="plot">
            <small>{numeric(high, 7)}</small>
            <svg viewBox="0 0 250 120" aria-label="Sweep result">
              <polyline
                stroke="var(--blue)"
                strokeWidth="2"
                fill="none"
                points={ys
                  .map((y, i) =>
                    [6 + (i * 238) / Math.max(1, ys.length - 1), high === low ? 60 : 110 - (100 * (y - low)) / (high - low)].join(
                      ",",
                    ),
                  )
                  .join(" ")}
              />
              {ys.map((y, i) => (
                <circle
                  key={i}
                  cx={6 + (i * 238) / Math.max(1, ys.length - 1)}
                  cy={high === low ? 60 : 110 - (100 * (y - low)) / (high - low)}
                  r="3"
                  fill="var(--blue)"
                >
                  <title>
                    {scan.rows[i][0]} {scan.unit} · {y}
                  </title>
                </circle>
              ))}
            </svg>
            <small>{numeric(low, 7)}</small>
            <div className="spread">
              <small>{numeric(scan.rows[0][0])}</small>
              <small>{scan.unit}</small>
              <small>{numeric(scan.rows.at(-1)![0])}</small>
            </div>
          </div>
          <button
            onClick={() =>
              download(
                [["parameter (" + scan.unit + ")", ...scan.labels].join(","), ...scan.rows.map((r) => r.join(","))].join("\n"),
                "sweep.csv",
              )
            }
          >
            <Download />
            Export sweep
          </button>
        </Group>
      )}
    </>
  );
}
