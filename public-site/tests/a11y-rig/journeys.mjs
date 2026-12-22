import { launch, scene, sleep } from "./lib.mjs";
const s = await launch(); await s.view(1440, 780); await s.open();
const where = `(() => { const a = document.activeElement; const d = !a || a === document.body ? "BODY (focus lost)" : a.tagName.toLowerCase() + (a.id ? "#" + a.id : "") + (a.dataset.do ? "[" + a.dataset.do + "]" : "") + " '" + (a.innerText || a.value || "").replace(/\\s+/g, " ").trim().slice(0, 30) + "'"; return { focus: d, say: document.getElementById("say").textContent, title: document.title, h1: (document.querySelector("h1")?.innerText || "").replace(/\\s+/g, " ").slice(0, 40), hash: location.hash }; })()`;
const show = async (label) => console.log(label.padEnd(46), JSON.stringify(await s.run(where)));
async function tabTo(re, max = 25) { for (let i = 0; i < max; i++) { await s.key("Tab"); const w = await s.run(where); if (new RegExp(re).test(w.focus)) return true; } return false; }

console.log("--- J1 first visit, keyboard only");
await scene(s, "first-home");
await s.run(`document.getElementById("name").focus()`);
await s.run(`(()=>{const i=document.getElementById("name"); i.select(); return 1})()`);
await s.type("Anna"); await show("typed Anna in name box");
await s.key("Enter"); await sleep(150); await show("Enter in name box");
console.log("   (first visit has not done setup, so a setup screen is expected)");
await tabTo("camon-setup"); await show("tab to Turn on the camera");
await s.key("Enter"); await sleep(100); await show("pressed Turn on the camera");
await s.key("Tab"); await show("next Tab after that");
await tabTo("seen"); await show("tab to Pretend my hand is seen");
await s.key("Enter"); await sleep(100); await show("pressed it");
await s.key("Tab"); await show("next Tab after that");

console.log("\n--- J2 lesson with the pretend camera (stands for the real camera result)");
await scene(s, "lesson-b");
await tabTo("\\[sign\\]"); await show("tab to Pretend I signed it");
await s.key("Enter"); await sleep(120); await show("Enter (holding)");
await sleep(1200); await show("after hold finishes (passed)");
await s.key("Tab"); await show("next Tab");
await s.key("Tab"); await show("next Tab again");

console.log("\n--- J3 quiz");
await scene(s, "quiz-idle");
await tabTo("\\[sign\\]"); await s.key("Enter"); await sleep(2300); await show("quiz passed (focus + live text)");
await tabTo("\\[next\\]"); await show("tab to Next letter");
const before = await s.run(where);
await s.key("Enter"); await sleep(150); const after = await s.run(where);
console.log("pressed Next letter ->", JSON.stringify(after)); 
console.log("   changed h1:", before.h1 !== after.h1, "| title changed:", before.title !== after.title, "| live text changed:", before.say !== after.say);

console.log("\n--- J3b quiz: miss then skip");
await scene(s, "quiz-idle"); await s.run(`Q=null;T.letter=null;paint();1`);
await tabTo("\\[misread\\]"); await s.key("Enter"); await sleep(120); await show("misread pressed");
await tabTo("\\[skip\\]"); await s.key("Enter"); await sleep(150); await show("Skip pressed");

console.log("\n--- J4 camera gate and blocked");
await scene(s, "cam-gate");
await tabTo("camgo"); await s.key("Enter"); await sleep(120); await show("Turn on the camera pressed");
await scene(s, "cam-blocked");
await tabTo("camretry"); await s.key("Enter"); await sleep(120); await show("'I've allowed it, try again' pressed");

console.log("\n--- J5 signing-hand switch, spacing 'Got it', theme");
await scene(s, "lesson-b");
await tabTo("handed"); await s.key("Enter"); await sleep(120); await show("Signing hand toggled");
await scene(s, "result-held");
// Enter only on the button itself: on any other control it would act on that one, and could leave the page.
if (await tabTo("spacing-ok")) { await s.key("Enter"); await sleep(120); await show("'Got it' pressed"); }
else console.log("'Got it' is not on this screen, so it was not pressed");

console.log("\n--- J6 route change by keyboard");
await scene(s, "back-home");
await s.run(`document.querySelector('nav a[href="#/course"]').focus()`); await s.key("Enter"); await sleep(250); await show("Enter on 'All 26'");
const ring = await s.run(`(() => { const m = document.getElementById("main"); const cs = getComputedStyle(m); return { outline: cs.outlineStyle + " " + cs.outlineWidth + " " + cs.outlineColor, fv: m.matches(":focus-visible") }; })()`);
console.log("main's own focus outline after a page change:", JSON.stringify(ring));
await s.key("Tab"); await show("next Tab after page change");

console.log("\n--- J7 skip link");
await s.open(); await sleep(300);
await s.key("Tab"); await show("very first Tab on a fresh load");
await s.key("Enter"); await sleep(100); await show("Enter on skip link");

console.log("\n--- J8 details (reminder) by keyboard");
await scene(s, "result-lesson");
await tabTo("Add a reminder"); await s.key("Enter"); await sleep(100);
console.log("   open after Enter:", await s.run(`document.querySelector('details.remind').open`));
await s.key("Tab"); await show("Tab into the form");
console.log("errors", s.errors); s.close();
