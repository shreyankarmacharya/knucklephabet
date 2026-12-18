import { launch, scene, SCENES, sleep } from "./lib.mjs";
const s = await launch(); await s.view(1440, 780); await s.open();
for (const n of Object.keys(SCENES)) {
  try { await scene(s, n); const r = await s.run(`({h: location.hash, t: document.title, h1: document.querySelector('h1')?.innerText?.slice(0,50) ?? null, L: typeof T!=="undefined"?T.letter:null, q: !!document.querySelector('.quiz'), st: document.querySelector('.quiz')?.dataset.state ?? null})`); console.log(n.padEnd(18), JSON.stringify(r)); } catch (e) { console.log(n, "ERR", e.message); }
}
console.log("errors:", s.errors); s.close();
