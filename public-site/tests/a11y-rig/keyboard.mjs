import { launch, scene, SCENES, sleep } from "./lib.mjs";
import { writeFileSync } from "node:fs";

const HELPERS = `
  window.__p = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(/[ ,\\/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p[3] ?? 1 }; };
  window.__over = (t, b) => { const a = t.a + b.a * (1 - t.a); return { r: (t.r * t.a + b.r * b.a * (1 - t.a)) / a, g: (t.g * t.a + b.g * b.a * (1 - t.a)) / a, b: (t.b * t.a + b.b * b.a * (1 - t.a)) / a, a }; };
  window.__lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  window.__ratio = (a, b) => { const x = __lum(a), y = __lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  window.__bgAt = (x, y) => { const dark = matchMedia("(prefers-color-scheme: dark)").matches && !document.documentElement.style.colorScheme.match(/^light$/) || document.documentElement.style.colorScheme === "dark"; let bg = dark ? { r: 18, g: 18, b: 18, a: 1 } : { r: 255, g: 255, b: 255, a: 1 }; const st = document.elementsFromPoint(Math.max(1, Math.min(innerWidth - 1, x)), Math.max(1, Math.min(innerHeight - 1, y))).reverse(); for (const e of st) { const c = __p(getComputedStyle(e).backgroundColor); if (c && c.a > 0) bg = __over(c, bg); } return bg; };
  window.__desc = (el) => { if (!el) return null; const t = (el.innerText || el.value || el.getAttribute("aria-label") || el.placeholder || "").replace(/\\s+/g, " ").trim().slice(0, 34); return el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.dataset?.do ? "[" + el.dataset.do + "]" : "") + " '" + t + "'"; };
  window.__focusInfo = () => { const el = document.activeElement; if (!el || el === document.body) return { body: true }; const cs = getComputedStyle(el), r = el.getBoundingClientRect();
    const ow = parseFloat(cs.outlineWidth) || 0, hasOutline = cs.outlineStyle !== "none" && ow > 0; const shadow = cs.boxShadow !== "none";
    let ind = null; if (hasOutline) ind = __p(cs.outlineColor);
    // Just past the ring's outer edge, which is inside the element when the offset is negative.
    const out = Math.max(ow, 0) + (parseFloat(cs.outlineOffset) || 0) + 1;
    const bg = __bgAt(r.left + r.width / 2, r.top - out);
    const bg2 = __bgAt(r.left + r.width / 2, r.bottom + out);
    return { d: __desc(el), outline: hasOutline ? cs.outlineStyle + " " + cs.outlineWidth + " " + cs.outlineColor + " off " + cs.outlineOffset : "none", shadow, fv: el.matches(":focus-visible"),
      ratio: ind ? +Math.min(__ratio(ind, bg), __ratio(ind, bg2)).toFixed(2) : null, inView: r.top >= 0 && r.bottom <= innerHeight && r.left >= 0 && r.right <= innerWidth, w: Math.round(r.width), h: Math.round(r.height), top: Math.round(r.top), left: Math.round(r.left) }; };
  true`;

const s = await launch(); await s.view(1440, 780); await s.open();
await s.run(HELPERS);
const report = { tab: {}, unreachable: {}, noRing: new Set(), lowRing: [], loss: [], notes: [] };

async function tabThrough(label, max = 70) {
  const name = label.split('|')[0];
  await scene(s, name, { settle: 150 });
  await s.run(`document.activeElement?.blur?.(); window.scrollTo(0,0); true`);
  const stops = [];
  for (let i = 0; i < max; i++) {
    await s.key("Tab");
    const f = await s.run(`__focusInfo()`);
    if (f.body) { stops.push({ body: true }); if (i > 0) break; continue; }
    if (stops.some((x) => x.d === f.d && x.top === f.top && x.left === f.left)) break;
    stops.push(f);
  }
  const interactive = await s.run(`[...document.querySelectorAll("a[href], button:not([disabled]), input, summary, select, textarea, [tabindex]:not([tabindex='-1'])")].filter((e) => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e); return r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && !e.closest("[hidden]") && !e.closest("details:not([open]) > :not(summary)"); }).map(__desc)`);
  const reached = new Set(stops.filter((x) => x.d).map((x) => x.d));
  const missed = interactive.filter((d) => !reached.has(d));
  report.tab[label] = stops.filter((x) => x.d).map((x) => x.d);
  report.unreachable[label] = missed;
  for (const st of stops) if (st.d) {
    if (st.outline === "none" && !st.shadow) report.noRing.add(label + " :: " + st.d);
    else if (st.ratio !== null && st.ratio < 3) report.lowRing.push(`${label} :: ${st.d} ring ${st.ratio}:1 (${st.outline})`);
    if (!st.inView) report.notes.push(`${label} :: ${st.d} focused but not fully in view (top ${st.top}, left ${st.left})`);
  }
}

for (const scheme of ["light", "dark"]) {
  await s.media({ scheme });
  for (const name of ["first-home", "setup-intro", "lesson-b", "lesson-c-hard", "lesson-j-moving", "compare", "cam-gate", "cam-blocked", "quiz-idle", "quiz-stuck", "quiz-nocam", "result-lesson", "result-held", "course", "me", "back-home", "hi-invite"]) {
    if (scheme === "dark" && !["first-home", "lesson-b", "quiz-idle", "result-lesson", "course", "back-home"].includes(name)) continue;
    await tabThrough(name + "|" + scheme.slice(0, 1)).catch((e) => report.notes.push(name + " ERR " + e.message));
  }
}
await s.media({ scheme: "light" });

report.noRing = [...report.noRing];
writeFileSync("keyboard.json", JSON.stringify(report, null, 1));
console.log("errors", s.errors);
s.close();
