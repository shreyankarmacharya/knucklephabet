import { launch, scene, sleep } from "./lib.mjs";
const s = await launch(); await s.open();
const CSS = `*{line-height:1.5 !important;letter-spacing:.12em !important;word-spacing:.16em !important} p{margin-bottom:2em !important}`;
const PROBE = `(() => {
  const vis = (e) => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e); return r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && !e.closest("[hidden]") && !e.closest("details.mock") && !e.closest(".vh") && !e.closest("details:not([open]) > :not(summary)"); };
  const clipped = [...document.querySelectorAll("main *, header *, footer *")].filter((e) => { if (!vis(e) || !e.innerText?.trim()) return false; const cs = getComputedStyle(e); const hid = ["hidden", "clip"].includes(cs.overflowX) || ["hidden", "clip"].includes(cs.overflowY); return hid && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1); }).map((e) => e.tagName.toLowerCase() + "." + String(e.className).split(" ")[0] + " '" + e.innerText.replace(/\\s+/g, " ").slice(0, 22) + "'");
  const ctl = [...document.querySelectorAll("a[href], button, input, summary")].filter(vis);
  const overlap = []; for (let i = 0; i < ctl.length; i++) for (let j = i + 1; j < ctl.length; j++) { const a = ctl[i].getBoundingClientRect(), b = ctl[j].getBoundingClientRect(); if (ctl[i].contains(ctl[j]) || ctl[j].contains(ctl[i])) continue; const w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top); if (w > 4 && h > 4) overlap.push((ctl[i].innerText || ctl[i].id).trim().slice(0, 14) + " x " + (ctl[j].innerText || ctl[j].id).trim().slice(0, 14)); }
  const spill = [...document.querySelectorAll("a.btn, button.btn, .col, .wall a, nav a")].filter((e) => vis(e) && (e.scrollWidth > e.clientWidth + 1)).map((e) => (e.innerText || "").trim().slice(0, 18));
  return { clipped: clipped.slice(0, 5), overlap: overlap.slice(0, 5), spill: spill.slice(0, 5), sideways: document.documentElement.scrollWidth - innerWidth }; })()`;
for (const [w, h, mob] of [[1280, 690, false], [390, 844, true]]) {
  await s.view(w, h, mob ? 3 : 1, mob); await s.open(); await sleep(200);
  await s.run(`(()=>{const st=document.createElement('style'); st.id='ts'; st.textContent=${JSON.stringify(CSS)}; document.head.append(st); return 1})()`);
  console.log(`\n### text spacing override at ${w}x${h}`);
  for (const sc of ["first-home-typed", "lesson-b", "cam-blocked", "quiz-idle", "quiz-stuck", "result-held", "course", "back-home", "setup-intro"]) {
    await scene(s, sc, { settle: 250 }); const r = await s.run(PROBE);
    const bad = []; if (r.clipped.length) bad.push("clipped " + JSON.stringify(r.clipped)); if (r.overlap.length) bad.push("overlap " + JSON.stringify(r.overlap)); if (r.spill.length) bad.push("text spills " + JSON.stringify(r.spill)); if (r.sideways > 0) bad.push("sideways +" + r.sideways);
    console.log(sc.padEnd(18), bad.length ? "<-- " + bad.join(" | ") : "ok");
  }
}
s.close();
