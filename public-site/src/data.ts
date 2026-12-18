import { HANDSHAPES } from "./content/handshapes";
import { LESSONS, MOTION, TIPS, CONTRASTS } from "./content/lessons";
import { MISREADS, HARD_TO_READ } from "./content/misreads";

export const D = { HANDSHAPES, LESSONS, MOTION, TIPS, CONTRASTS, MISREADS, HARD_TO_READ };

/* Each drawing becomes a data address, so the page needs no separate image files. */
const files = import.meta.glob<string>("./assets/hands/*.svg", { query: "?raw", import: "default", eager: true });
export const HANDS: Record<string, string> = {};
for (const [path, svg] of Object.entries(files)) {
  const found = /([A-Z])\.svg$/.exec(path);
  if (!found) continue;
  HANDS[found[1].toLowerCase()] = "data:image/svg+xml;base64," + btoa(String.fromCharCode(...new TextEncoder().encode(svg)));
}
