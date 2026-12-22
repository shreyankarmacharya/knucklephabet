// Every lesson, quiz and comparison screen fits a laptop window, and no screen scrolls sideways at any size.
import { launch, sleep } from "./lib.mjs";

const s = await launch();
const run = (expression) => s.run(expression);

const sizes = [[1280, 690], [1280, 720], [1440, 780], [1470, 830], [390, 844]];
const bad = []; let checked = 0;
for (const [w, h] of sizes) {
  await s.view(w, h, 1, w < 500);
  await s.send("Page.navigate", { url: s.url });
  await sleep(600);
  await run(`localStorage.clear(); camStarted = true; S.setup = true; S.nocam = false; save && save(); true`).catch(() => {});
  const routes = await run(`(() => {
    const r = [];
    D.LESSONS.forEach((set, i) => [...set].forEach((l, k) => { r.push("#/sign/" + i + "/" + k); }));
    D.LESSONS.forEach((set, i) => r.push("#/test/" + i));
    D.CONTRASTS.forEach((c) => { for (let k = 0; k < c.letters.length; k++) r.push("#/compare/" + c.letters + "/" + k); });
    "abcdefghijklmnopqrstuvwxyz".split("").forEach((l) => r.push("#/letter/" + l, "#/letter/" + l + "/recall"));
    r.push("#/", "#/course", "#/me");
    return r; })()`);
  for (const route of routes) {
    await run(`camStarted = true; location.hash = ${JSON.stringify(route)}; paint(); true`);
    await sleep(60);
    const m = await run(`({ shown: location.hash, sh: Math.ceil(document.querySelector('main').getBoundingClientRect().bottom), sw: document.documentElement.scrollWidth, ih: innerHeight, iw: innerWidth })`);
    checked++;
    if (m.sw > m.iw + 1 || (w >= 1000 && m.sh > m.ih + 1 && !['#/course','#/','#/me'].includes(m.shown))) bad.push(`${w}x${h} ${route} height ${m.sh}/${m.ih} width ${m.sw}/${m.iw}`);
    // A letter practised alone is checked again once passed, when both ways to go again are on screen.
    if (w >= 1000 && route.startsWith("#/letter/")) {
      await run(`(() => { if (T.letter === "j" || T.letter === "z") { document.querySelector("[data-do=self], [data-do=drew]").click(); } else { ACTIONS.sign(); } return true; })()`);
      await sleep(2150);
      const p = await run(`({ state: T.state, sh: Math.ceil(document.querySelector('main').getBoundingClientRect().bottom), ih: innerHeight })`);
      checked++;
      if (p.state !== "passed" || p.sh > p.ih + 1) bad.push(`${w}x${h} ${route} passed: ${p.state}, height ${p.sh}/${p.ih}`);
    }
  }
}
console.log(`checked ${checked} screens`);
console.log(bad.length ? "OVER:\n" + bad.join("\n") : "all fit");
console.log("script errors:", s.errors.length ? s.errors.join("\n") : "none");
s.close();
process.exit(bad.length || s.errors.length ? 1 : 0);
