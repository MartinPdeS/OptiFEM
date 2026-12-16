import { useState } from "react";
import { Search, ArrowUpRight, X } from "lucide-react";
import { catalog, ExampleName } from "./catalog";
import { previews } from "./previews";

export function Gallery({ open }: { open: (name: ExampleName) => void }) {
  const [category, filter] = useState("All"),
    [query, search] = useState("");
  const visible = catalog.filter(
    (entry) =>
      (category === "All" || entry[1] === category) && entry.join(" ").toLowerCase().includes(query.toLowerCase().trim()),
  );
  return (
    <div className="gallery">
      <div className="filters">
        <div className="categories">
          {["All", ...new Set(catalog.map((entry) => entry[1]))].map((group) => (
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
      <div className="models">
        {visible.map(([name, group, hint]) => (
          <button className="model" key={name} onClick={() => open(name)}>
            <img src={previews[name]} alt="" />
            <span className="caption">
              {group} ·{" "}
              {group === "Propagation"
                ? "Port powers"
                : group === "Thermal" || name === "Heated strip"
                  ? "Temperature"
                  : name === "Pockels strip" || group === "Electrical"
                    ? "Electric field"
                    : "Mode intensity"}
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
      <div className="gallery-note">Opens in a new tab · Field previews use individual scales</div>
    </div>
  );
}
