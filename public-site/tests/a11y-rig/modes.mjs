import { launch, scene, sleep } from "./lib.mjs";
import { writeFileSync } from "node:fs";
const s = await launch(); await s.view(1440, 780); await s.open();
const out = [];
async function grab(tag, scheme, scenes, extra = {}) {
  await s.media({ scheme, ...extra });
  for (const n of scenes) { await scene(s, n, { settle: 250 }); if (n === "quiz-holding") await sleep(600); await s.shot(`shots/${tag}-${n}.png`); out.push(`${tag}-${n}`); }
}
const DARK = ["first-home-typed", "lesson-b", "cam-blocked", "quiz-holding", "quiz-stuck", "result-held", "course", "back-home", "setup-hand", "compare"];
await grab("dark", "dark", DARK);
await grab("forced", "light", ["lesson-b", "quiz-idle", "course", "first-home-typed"], { forced: "active" });
await s.media({ scheme: "light" });
for (const kind of ["achromatopsia", "deuteranopia"]) {
  await s.send("Emulation.setEmulatedVisionDeficiency", { type: kind });
  for (const n of ["first-home-typed", "course", "quiz-stuck", "result-name"]) { await scene(s, n, { settle: 250 }); await s.shot(`shots/${kind}-${n}.png`); }
}
await s.send("Emulation.setEmulatedVisionDeficiency", { type: "none" });
// theme override: OS dark but the page set to light, and the reverse
await s.media({ scheme: "dark" }); await scene(s, "lesson-b"); await s.run(`S.theme='light';theme();paint();true`); await sleep(200);
console.log("OS dark + theme light ->", await s.run(`JSON.stringify({scheme: document.documentElement.style.colorScheme, bodyBg: getComputedStyle(document.body).backgroundColor, text: getComputedStyle(document.querySelector('.footer, footer')).color})`));
await s.shot("shots/override-oslark-pagelight.png");
await s.media({ scheme: "light" }); await s.run(`S.theme='dark';theme();paint();true`); await sleep(200);
console.log("OS light + theme dark ->", await s.run(`JSON.stringify({scheme: document.documentElement.style.colorScheme, bodyBg: getComputedStyle(document.body).backgroundColor})`));
await s.shot("shots/override-oslight-pagedark.png");
await s.run(`S.theme='system';theme();paint();true`);
console.log("errors", s.errors); s.close();
