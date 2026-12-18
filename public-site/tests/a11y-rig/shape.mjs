/* The privacy page's "the shape of your hand" link opens the box at the bottom, and "Back to reading" returns to the exact
   scroll position and the link. Real mouse and key input, at laptop and phone sizes, with the notice strip shown and dismissed. */
import { launch, sleep } from "./lib.mjs";

const s = await launch();
let failed = 0;
const check = (name, ok, detail) => { if (!ok) failed++; console.log(ok ? "ok  " : "FAIL", name, detail ?? ""); };

async function click(selector) {
  const box = await s.run(`(() => { const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect(); return { x: r.left + r.width / 2, y: r.top + r.height / 2 }; })()`);
  for (const type of ["mouseMoved", "mousePressed", "mouseReleased"]) {
    await s.send("Input.dispatchMouseEvent", { type, x: box.x, y: box.y, button: "left", buttons: type === "mousePressed" ? 1 : 0, clickCount: 1 });
  }
  await sleep(1200);
}

const state = () => s.run(`({ y: scrollY, open: document.getElementById("hand-shape").open, focus: document.activeElement.dataset?.do ?? document.activeElement.tagName })`);

for (const [w, h, mobile] of [[1280, 900, false], [390, 844, true]]) {
  for (const strip of ["notice shown", "notice dismissed"]) {
    for (const via of ["mouse", "keyboard"]) {
      const label = `${w}px, ${strip}, ${via}`;
      await s.view(w, h, 1, mobile);
      await s.open();
      await s.run(`localStorage.clear()`);
      await s.open();
      check(`${label}: starts with the notice ${strip === "notice shown" ? "visible" : "to be dismissed"}`, strip !== "notice shown" || (await s.run(`!document.getElementById("privacy-notice").hidden`)));
      if (mobile) await click("#phone-notice button");
      await s.run(`location.hash = "#/privacy"`); await sleep(500);
      if (strip === "notice dismissed") await click('button[data-do="privacy-ok"]');
      await s.run(`scrollTo(0, document.querySelector('[data-do="shape-open"]').getBoundingClientRect().top + scrollY - 160)`); await sleep(200);
      const before = await state();
      if (via === "mouse") await click('[data-do="shape-open"]');
      else { await s.run(`document.querySelector('[data-do="shape-open"]').focus({ preventScroll: true })`); await s.key("Enter"); await sleep(1200); }
      const opened = await state();
      check(`${label}: opens and focuses the summary`, opened.open && opened.y > before.y, JSON.stringify({ before: before.y, after: opened.y }));
      check(`${label}: focus is on the summary`, await s.run(`document.activeElement === document.querySelector("#hand-shape summary")`));
      if (via === "mouse") await click('[data-do="shape-back"]');
      else { await s.key("Tab"); await s.key("Enter"); await sleep(1200); }
      const back = await state();
      check(`${label}: back to the same scroll position`, Math.abs(back.y - before.y) <= 1, JSON.stringify({ saved: before.y, now: back.y }));
      check(`${label}: focus on the phrase, box closed`, back.focus === "shape-open" && !back.open, JSON.stringify(back));
    }
  }
}
// Reduced motion jumps instead of gliding, and must land in the same place.
await s.media({ reduced: "reduce" }); await s.view(1280, 900); await s.open(); await s.run(`location.hash = "#/privacy"`); await sleep(500);
await s.run(`scrollTo(0, 300)`); const y0 = await s.run("scrollY");
await s.run(`document.querySelector('[data-do="shape-open"]').scrollIntoView({block:"start"})`); const y1 = await s.run("scrollY");
await click('[data-do="shape-open"]'); await click('[data-do="shape-back"]');
check("reduced motion: back to the position the link was clicked from", Math.abs((await s.run("scrollY")) - y1) <= 1, JSON.stringify({ y0, y1 }));
console.log("errors:", s.errors);
s.close();
process.exit(failed || s.errors.length ? 1 : 0);
