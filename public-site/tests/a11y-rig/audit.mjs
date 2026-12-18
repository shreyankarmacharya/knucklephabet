import { launch, scene, SCENES, sleep } from "./lib.mjs";
import { writeFileSync } from "node:fs";

// Runs in the page: contrast of every text run, tap targets, headings, landmarks, copy rules.
const PAGEFN = `(() => {
  const parse = (c) => { const m = c.match(/rgba?\\(([^)]+)\\)/); if (!m) return null; const p = m[1].split(/[ ,\\/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p[3] ?? 1 }; };
  const over = (top, bot) => { const a = top.a + bot.a * (1 - top.a); return a === 0 ? { r: 0, g: 0, b: 0, a: 0 } : { r: (top.r * top.a + bot.r * bot.a * (1 - top.a)) / a, g: (top.g * top.a + bot.g * bot.a * (1 - top.a)) / a, b: (top.b * top.a + bot.b * bot.a * (1 - top.a)) / a, a }; };
  const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
  const ratio = (a, b) => { const x = lum(a), y = lum(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); };
  const canvas = parse(getComputedStyle(document.documentElement).backgroundColor) ; 
  const scheme = matchMedia("(prefers-color-scheme: dark)").matches;
  const base = canvas && canvas.a > 0 ? canvas : (getComputedStyle(document.documentElement).colorScheme.includes("dark") && !getComputedStyle(document.documentElement).colorScheme.includes("light") ? { r: 18, g: 18, b: 18, a: 1 } : { r: 255, g: 255, b: 255, a: 1 });
  const visible = (el) => { const r = el.getBoundingClientRect(); const cs = getComputedStyle(el); return r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && cs.display !== "none" && !el.closest("[hidden]") && !el.closest(".vh") && !el.closest("details.mock") && !el.closest("details:not([open]) > :not(summary)"); };
  const out = { low: [], small: [], tap: [], tapInline: [], gradient: [] };
  const seen = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const n = walker.currentNode; if (!n.textContent.trim()) continue;
    const el = n.parentElement; if (!el || !visible(el) || el.closest("script,style")) continue;
    const range = document.createRange(); range.selectNodeContents(n); const rr = range.getBoundingClientRect(); if (rr.width < 1 || rr.height < 1) continue;
    const cs = getComputedStyle(el);
    let fg = parse(cs.color); if (!fg) continue;
    let op = 1; for (let e = el; e; e = e.parentElement) op *= parseFloat(getComputedStyle(e).opacity);
    // background: composite everything under the text's centre, bottom up, until the text's own element
    const x = Math.min(Math.max(rr.left + rr.width / 2, 1), innerWidth - 1), y = Math.min(Math.max(rr.top + rr.height / 2, 1), innerHeight - 1);
    let stack = rr.top >= 0 && rr.bottom <= innerHeight ? document.elementsFromPoint(x, y) : null;
    let bg;
    if (stack) {
      const idx = stack.findIndex((e) => e === el || el.contains(e) || e.contains(el)); 
      const own = stack.slice(stack.findIndex((e) => e === el || e.contains(el))).reverse();
      bg = { ...base };
      for (const e of own) { const c = parse(getComputedStyle(e).backgroundColor); if (c && c.a > 0) bg = over(c, bg); }
    } else {
      bg = { ...base }; const chain = []; for (let e = el; e; e = e.parentElement) chain.unshift(e);
      for (const e of chain) { const c = parse(getComputedStyle(e).backgroundColor); if (c && c.a > 0) bg = over(c, bg); }
    }
    if (op < 1) fg = { ...fg, a: fg.a * op };
    const fgc = over(fg, bg);
    const size = parseFloat(cs.fontSize), bold = parseInt(cs.fontWeight) >= 700;
    const large = size >= 24 || (size >= 18.66 && bold);
    const need = large ? 3 : 4.5;
    const cr = ratio(fgc, bg);
    const key = el.tagName + "." + el.className + "|" + n.textContent.trim().slice(0, 30);
    if (seen.has(key)) continue; seen.add(key);
    if (cr < need) out.low.push({ text: n.textContent.trim().slice(0, 40), el: el.tagName.toLowerCase() + (el.className ? "." + String(el.className).split(" ")[0] : ""), ratio: +cr.toFixed(2), need, size, fg: cs.color, bg: "rgb(" + [bg.r, bg.g, bg.b].map(Math.round) + ")" });
    if (size < 14) out.small.push({ text: n.textContent.trim().slice(0, 40), size, el: el.tagName.toLowerCase() + "." + String(el.className).split(" ")[0] });
  }
  document.querySelectorAll("a[href], button, input:not([type=hidden]), select, textarea, summary").forEach((el) => {
    if (!visible(el)) return; const r = el.getBoundingClientRect(); const inline = el.tagName === "A" && getComputedStyle(el).display === "inline" && !!el.closest("p, li:not(.col)");
    const rec = { el: el.tagName.toLowerCase() + (el.className ? "." + String(el.className).split(" ")[0] : ""), text: (el.innerText || el.value || el.getAttribute("aria-label") || "").trim().slice(0, 28), w: Math.round(r.width), h: Math.round(r.height) };
    if (r.width < 24 || r.height < 24) (inline ? out.tapInline : out.tap).push({ ...rec, lvl: "under24" });
    else if (r.width < 44 || r.height < 44) (inline ? out.tapInline : out.tap).push({ ...rec, lvl: "under44" });
  });
  document.querySelectorAll("*").forEach((el) => { if (!visible(el)) return; const cs = getComputedStyle(el); if (cs.backgroundImage.includes("gradient")) out.gradient.push(el.tagName + "." + el.className); });
  out.headings = [...document.querySelectorAll("h1,h2,h3,h4,h5,h6")].filter(visible).map((h) => h.tagName + ":" + h.innerText.replace(/\\s+/g, " ").slice(0, 40));
  out.hiddenHeadings = [...document.querySelectorAll("h1,h2,h3")].filter((h) => !visible(h)).length;
  out.landmarks = { header: document.querySelectorAll("header").length, nav: document.querySelectorAll("nav").length, main: document.querySelectorAll("main").length, footer: document.querySelectorAll("footer").length };
  out.title = document.title; out.lang = document.documentElement.lang;
  const text = document.body.innerText;
  out.emDash = (text.match(/\\u2014/g) || []).length; out.enDash = (text.match(/\\u2013/g) || []).length;
  out.emoji = [...text.matchAll(/\\p{Extended_Pictographic}/gu)].map((m) => m[0]);
  out.clickableNotFocusable = [...document.querySelectorAll("[data-do]")].filter((e) => !["BUTTON", "A", "INPUT"].includes(e.tagName)).map((e) => e.tagName + "." + e.className);
  out.inputs = [...document.querySelectorAll("input,select,textarea")].filter(visible).map((i) => ({ id: i.id, type: i.type, labelled: !!(i.labels && i.labels.length) || !!i.getAttribute("aria-label") || !!i.getAttribute("aria-labelledby"), placeholder: i.placeholder }));
  out.imgNoName = [...document.querySelectorAll("[role=img]")].filter((e) => visible(e) && !e.getAttribute("aria-label")).length;
  out.scrollW = document.documentElement.scrollWidth - innerWidth;
  return out;
})()`;

async function axProblems(s) {
  const r = await s.send("Accessibility.getFullAXTree");
  const nodes = r.result.nodes.filter((n) => !n.ignored);
  const named = (n) => (n.name?.value ?? "").trim().length > 0;
  const interactive = new Set(["button", "link", "textbox", "checkbox", "combobox", "searchbox", "menuitem", "switch", "tab"]);
  const unnamed = nodes.filter((n) => interactive.has(n.role?.value) && !named(n)).map((n) => n.role.value + " (unnamed)");
  const imgs = nodes.filter((n) => n.role?.value === "img").map((n) => n.name?.value || "(no name)");
  const live = nodes.filter((n) => (n.properties || []).some((p) => p.name === "live" && p.value.value !== "off")).map((n) => n.role.value + ":" + (n.name?.value || "").slice(0, 24));
  const links = nodes.filter((n) => n.role?.value === "link").map((n) => n.name?.value);
  const dupLinks = [...new Set(links.filter((x, i) => x && links.indexOf(x) !== i))];
  return { unnamed, imgs, live, dupLinks };
}

const results = {};
const s = await launch();
await s.view(1440, 780); await s.open();
for (const scheme of ["light", "dark"]) {
  await s.media({ scheme });
  for (const name of Object.keys(SCENES)) {
    await scene(s, name, { settle: 150 });
    if (name === "quiz-holding") await sleep(0); 
    const r = await s.run(PAGEFN);
    r.ax = await axProblems(s);
    results[`${name}|${scheme}`] = r;
  }
}
results._errors = s.errors;
writeFileSync("audit.json", JSON.stringify(results, null, 1));
s.close();
console.log("done", Object.keys(results).length);
