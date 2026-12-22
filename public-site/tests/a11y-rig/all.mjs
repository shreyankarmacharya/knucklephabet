// Runs every checking script one after another (in parallel they starve each other's timers and fail at random), and
// exits non-zero if any of them failed. A script fails when it exits non-zero, prints a FAIL line, or reports script errors.
// The baseline scripts (audit, keyboard, modes, zoom, spacing, names) write files to compare by eye and are not run here.
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = fileURLToPath(new URL(".", import.meta.url));
const scripts = ["smoke", "journeys", "shape", "fit", "camera", "qa-fixes", "followup", "escape", "privacy", "letter"];
const failed = [];
for (const name of scripts) {
  const started = Date.now();
  const run = spawnSync(process.execPath, [`${name}.mjs`], { cwd: here, encoding: "utf8", timeout: 15 * 60_000 });
  const out = (run.stdout ?? "") + (run.stderr ?? "");
  const bad = out.split("\n").filter((line) => /^FAIL\b/.test(line) || /^errors:? (?!\[\]$)(?!none$)/.test(line) || /^script errors: (?!none$)/.test(line));
  const ok = run.status === 0 && !bad.length;
  console.log(`${ok ? "pass" : "FAIL"}  ${name}  (${Math.round((Date.now() - started) / 1000)}s)`);
  if (!ok) {
    failed.push(name);
    for (const line of bad.length ? bad : out.trim().split("\n").slice(-5)) console.log("      " + line);
  }
}
console.log(failed.length ? `\nFailed: ${failed.join(", ")}` : "\nAll rig scripts passed");
process.exit(failed.length ? 1 : 0);
