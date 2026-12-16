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
copyFileSync("index.html", outdir + "/index.html");
writeFileSync(
  outdir + "/NOTICE.txt",
  ["react", "react-dom", "scheduler", "lucide-react"]
    .map((n) => n + "\n" + readFileSync("node_modules/" + n + "/LICENSE", "utf8"))
    .join("\n"),
);
