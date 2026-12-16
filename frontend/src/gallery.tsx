import { useState } from "react";
import { Search, ArrowUpRight, X } from "lucide-react";
import { previews, captions } from "./previews";

type Entry<Name extends string> = readonly [Name, string, string];
export function Gallery<Name extends string>({
  open,
  catalog,
  additions = [],
  note,
}: {
  open: (name: Name) => void;
  catalog: readonly Entry<Name>[];
  additions?: readonly Entry<Name>[];
  note: string;
}) {
  const [category, filter] = useState("All"),
    [query, search] = useState("");
  const visible = (category === "New" ? additions : catalog).filter(
    (entry) =>
      (category === "All" || category === "New" || entry[1] === category) &&
      [...entry, captions[entry[0]]].join(" ").toLowerCase().includes(query.toLowerCase().trim()),
  );
  return (
    <div className="gallery">
      <div className="filters">
        <div className="categories">
          {["All", ...(additions.length ? ["New"] : []), ...new Set(catalog.map((entry) => entry[1]))].map((group) => (
            <button key={group} aria-pressed={category === group} onClick={() => filter(group)}>
              {group}
            </button>
          ))}
        </div>
        <div className="search">
          <Search />
          <input
            placeholder="Find an example"
            aria-label="Find an example"
            type="search"
            value={query}
            onChange={(e) => search(e.target.value)}
          />
        </div>
      </div>
      <div className="models" key={category + ":" + query}>
        {visible.map(([name, group, hint]) => (
          <button className="model" key={name} onClick={() => open(name)}>
            <img src={previews[name]} alt="" />
            <span className="caption">
              {group} · {captions[name]}
            </span>
            <strong>
              {name}
              <ArrowUpRight />
            </strong>
            <span>{hint}</span>
          </button>
        ))}
        {!visible.length && (
          <div className="no-match">
            No matching examples
            <button
              onClick={() => {
                search("");
                filter("All");
              }}
            >
              <X /> Clear filters
            </button>
          </div>
        )}
      </div>
      <div className="gallery-note">
        {visible.length} of {catalog.length} · {note} · Individual color scales
      </div>
    </div>
  );
}
