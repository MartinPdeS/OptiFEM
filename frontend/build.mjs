import { build } from "esbuild";
import { readFileSync, writeFileSync, copyFileSync } from "node:fs";
const outdir = process.env.STUDIO_OUT || "../OptiFEM/assets";
await build({
  entryPoints: ["src/app.tsx"],
  bundle: true,
  minify: true,
  legalComments: "inline",
  outdir,
  target: ["es2022"],
  define: { "process.env.NODE_ENV": '"production"' },
});
// Three.js embeds GLSL with trailing tabs and spaces in template strings.
const bundle = outdir + "/app.js";
writeFileSync(bundle, readFileSync(bundle, "utf8").replace(/[ \t]+$/gm, ""));
copyFileSync("index.html", outdir + "/index.html");
writeFileSync(
  outdir + "/NOTICE.txt",
  ["react", "react-dom", "scheduler", "lucide-react", "three"]
    .map((n) => n + "\n" + readFileSync("node_modules/" + n + "/LICENSE", "utf8"))
    .join("\n"),
);
