// Practising one letter alone (#/letter/x and #/letter/x/recall): the two ways to go again, nothing leading on to
// another letter, and a retry that waits for the hand to leave the letter just passed. Needs `npm run build:test` first.
import { FIRST, launch, NOCAM, RET, sleep, suite } from "./lib.mjs";

const { check, finish, sessions } = suite();
const s = await launch();
sessions.push(s);
await s.view(1280, 720);
await s.open();

const where = () => s.run("location.pathname+location.hash");
const text = (sel) => s.run(`(document.querySelector(${JSON.stringify(sel)})?.textContent??'').replace(/\\s+/g,' ').trim()`);
const h1 = () => text("main h1");
const click = async (sel) => { await s.run(`(document.querySelector(${JSON.stringify(sel)}).click(),1)`); await sleep(200); };
const state = () => s.run("T.state");
const caption = () => text("figure.mirror figcaption");
const mark = (l) => s.run(`S.marks[${JSON.stringify(l)}]??null`);
// The ways to go again, in the order shown: each one's words, what it is and whether it is the main one.
const choices = () => s.run(`[...document.querySelectorAll('main a.btn, main button.btn')].filter(b=>/^Retry/.test(b.textContent.trim())).map(b=>b.textContent.trim()+'|'+b.tagName+'|'+(b.classList.contains('line')?'outlined':'primary'))`);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
/* Sets the learner up, then opens an address. Home first, so nothing of the last try is left. */
const go = async (hash, pre = RET) => {
  await s.run(`(()=>{location.hash='#/';paint();${pre};save();return 1})()`);
  await sleep(150);
  await s.run(`(location.hash=${JSON.stringify(hash)},1)`);
  await sleep(300);
};
/* What the camera reads, 100 ms apart, for this long. Null is no hand. */
let clock = 1e6;
const read = async (letter, ms) => {
  await s.run(`(()=>{for(let t=${clock};t<=${clock + ms};t+=100)onReading(${letter ? `{letter:'${letter}',probability:1}` : "null"},t);return 1})()`);
  clock += ms + 100;
  await sleep(60);
};
const tabTo = async (words) => {
  for (let i = 0; i < 25; i++) {
    await s.key("Tab");
    if (await s.run(`(document.activeElement?.textContent??'').replace(/\\s+/g,' ').trim()===${JSON.stringify(words)}`)) return true;
  }
  return false;
};
const press = async (words) => {
  const found = await tabTo(words);
  if (found) await s.key("Enter");
  await sleep(300);
  return found;
};
const LOOK_PASSED = ["Retry without looking|A|primary", "Retry after looking|BUTTON|outlined"];
const RECALL_PASSED = ["Retry without looking|BUTTON|primary", "Retry after looking|A|outlined"];
const focused = () => s.run("(document.activeElement?.textContent??'').replace(/\\s+/g,' ').trim()");

console.log("-- from the letter's own page");
await s.run(`(()=>{${RET};save();return 1})()`);
await s.send("Page.navigate", { url: s.url + "alphabet/x/" });
await sleep(900);
await s.run("(window.__same=1,camStarted=true,1)");
await click("main a.btn");
check("Practise X opens the practice in place", (await where()) === "/alphabet/x/#/letter/x" && (await s.run("window.__same===1")) && (await h1()) === "Letter X", await where());
check("the tab is named for the letter", (await s.run("document.title")) === "Letter X | Knucklephabet");
check("the way back to the guide is a link, with no lesson strip or count", (await s.run("document.querySelector('.crumb a').getAttribute('href')")) === "/alphabet/x/" && !(await s.run("!!document.querySelector('.word-strip, .spelled, .count')")));
await s.send("Page.navigate", { url: s.url });
await sleep(900);

console.log("\n-- looking, then without looking");
await go("#/letter/x");
check("before a pass there is one link to try without looking", (await text(".you a.btn")) === "Try without looking" && same(await choices(), []));
check("and a quieter way into the alphabet", (await text(".whole")) === "Want the whole alphabet? Continue learning" && (await s.run("document.querySelector('.whole a').getAttribute('href')")).startsWith("/#/"));
const before = await mark("x");
await read("x", 1100);
check("the camera passes X", (await state()) === "passed", await state());
check("then both choices show, without looking first", same(await choices(), LOOK_PASSED), await choices());
check("a pass while looking records nothing", before === null && (await mark("x")) === null, await mark("x"));
check("Retry after looking works by keyboard, in place", (await press("Retry after looking")) && (await where()) === "/#/letter/x" && (await state()) === "idle", await where());

console.log("\n-- the hand still up");
check("the retry asks for the hand to be lowered", (await caption()) === "Lower your hand, then sign X again", await caption());
await read("x", 3000);
check("the same hand never passes again", (await state()) === "idle" && same(await choices(), []), await state());
await read(null, 0);
await read("x", 1500);
check("one reading without a hand is not the hand leaving", (await state()) === "idle" && (await caption()) === "Lower your hand, then sign X again", await caption());
await read(null, 500);
check("once it has been away, the caption goes back", !(await caption()).startsWith("Lower"), await caption());
await read("x", 1100);
check("and X passes again", (await state()) === "passed");
check("focus goes to the main choice", (await focused()) === "Retry without looking", await focused());

check("Retry without looking works by keyboard", (await press("Retry without looking")) && (await where()) === "/#/letter/x/recall", await where());
check("it starts straight away with no drawing", (await h1()) === "Sign the letter X" && !(await s.run("!!document.querySelector('.quiz .hand, .setup')")), await h1());
check("the tab says it is without looking", (await s.run("document.title")) === "Sign X without looking | Knucklephabet");
check("before a pass the other choice is to look", (await text(".actions a.btn.line")) === "Look at X" && !(await s.run("!!document.querySelector('[data-do=skip], [data-do=next]')")));
check("the wait carries over to the other view", (await caption()) === "Lower your hand, then sign X again", await caption());
await read("x", 3000);
check("without looking, the same hand does not pass either", (await state()) === "idle", await state());
await read("a", 500);
await read("x", 2100);
check("another letter counts as leaving, then X passes", (await state()) === "passed", await state());
check("the pass is recorded as a quiz pass is", (await mark("x")) === "once", await mark("x"));
check("both choices show in the same order", same(await choices(), RECALL_PASSED), await choices());
check("Retry without looking works by keyboard, in place", (await press("Retry without looking")) && (await where()) === "/#/letter/x/recall" && (await state()) === "idle", await state());
await read("x", 3000);
check("a retry in place waits for the hand too", (await state()) === "idle" && (await caption()) === "Lower your hand, then sign X again", await caption());
await read(null, 500);
await read("x", 2100);
check("then X passes, with focus on the main choice", (await state()) === "passed" && (await focused()) === "Retry without looking", await focused());
check("Retry after looking goes to the drawing", (await press("Retry after looking")) && (await where()) === "/#/letter/x" && (await h1()) === "Letter X", await where());
await go("#/letter/a");
await read("a", 1100);
check("a try at another letter does not wait", (await state()) === "passed", await state());

console.log("\n-- misses");
await go("#/letter/x/recall");
await read("d", 4100);
check("a steady wrong letter is a miss", (await state()) === "missed", await state());
await click("[data-do=again]");
await read("d", 4100);
check("two misses show the comparison", (await h1()) === "Have a look", await h1());
const stuck = await s.run("[...document.querySelectorAll('.stuck .actions .btn')].map(b=>b.textContent.trim()+'|'+b.tagName)");
check("with Mine matches, Try again and a link to look, and no Skip", same(stuck, ["Mine matches|BUTTON", "Try again|BUTTON", "Retry after looking|A"]), stuck);
await click("[data-do=self]");
check("marking it gives the same two choices", same(await choices(), RECALL_PASSED), await choices());

console.log("\n-- nothing leads to another letter");
const strays = [];
const look = async (l, label) => {
  const found = await s.run(`(()=>{const ok=['/alphabet/${l}/','#/letter/${l}','#/letter/${l}/recall'];return [
    ...[...document.querySelectorAll('main a')].filter(a=>!a.closest('.whole')&&!ok.includes(a.getAttribute('href'))).map(a=>a.getAttribute('href')),
    ...[...document.querySelectorAll('main [data-do]')].map(b=>b.dataset.do).filter(d=>['next','skip','motion'].includes(d))]})()`);
  if (found.length) strays.push(`${l} ${label}: ${found.join(" ")}`);
};
for (const l of "abcdefghijklmnopqrstuvwxyz") {
  const moving = "jz".includes(l);
  await go(`#/letter/${l}`);
  await look(l, "look");
  if (moving) await click("[data-do=self]");
  else await read(l, 1100);
  await look(l, "look passed");
  await go(`#/letter/${l}/recall`);
  await look(l, "recall");
  if (moving) await click("[data-do=drew]");
  else { await read(null, 500); await read(l, 2100); }
  await look(l, "recall passed");
  if ((await state()) !== "passed") strays.push(`${l} did not pass`);
}
check("no letter offers another, in either view, before or after a pass", !strays.length, strays.slice(0, 8));

console.log("\n-- J and Z");
for (const l of ["j", "z"]) {
  await go(`#/letter/${l}`);
  check(`${l}: looking has I drew it and no camera`, (await text(".moving .btn")) === "I drew it" && !(await s.run("!!document.querySelector('.mirror, .live-slot, .cam-state')")));
  await press("I drew it");
  check(`${l}: by keyboard, then the two choices with focus on the main one`, same(await choices(), LOOK_PASSED) && (await focused()) === "Retry without looking", await focused());
  await click("[data-do=again]");
  check(`${l}: retrying shows I drew it again`, (await text(".moving .btn")) === "I drew it");
  await go(`#/letter/${l}/recall`);
  check(`${l}: without looking has no camera or drawing`, !(await s.run("!!document.querySelector('.mirror, .live-slot, .quiz .hand')")));
  await click("[data-do=drew]");
  check(`${l}: I drew it gives the two choices`, same(await choices(), RECALL_PASSED) && (await mark(l)) === "self", await choices());
}

console.log("\n-- camera off and unavailable");
await go("#/letter/x", NOCAM("{}", "Sam"));
check("looking says the camera is off and offers to compare", (await text(".cam-state h2")) === "Camera off" && (await text("[data-do=self]")) === "Mine matches the drawing");
await click("[data-do=self]");
check("marking it gives the two choices", same(await choices(), LOOK_PASSED), await choices());
await go("#/letter/x/recall", NOCAM("{}", "Sam"));
check("without looking offers the drawing to compare", (await text("[data-do=peek]")) === "Show me the drawing");
await click("[data-do=peek]");
check("the comparison has the link to look, not Skip", (await text(".stuck a.btn")) === "Retry after looking" && !(await s.run("!!document.querySelector('[data-do=skip]')")));
for (const [cam, heading] of [["blocked", "The camera is blocked"], ["none", "No camera found"], ["loading", "Getting the hand reader ready"]]) {
  await go("#/letter/x", RET + `CAM='${cam}';`);
  check(`camera ${cam}: looking says so`, (await text(".cam-state h2")) === heading, await text(".cam-state h2"));
}

console.log("\n-- first run");
for (const hash of ["#/letter/x", "#/letter/x/recall"]) {
  await go(hash, FIRST);
  check(`${hash}: setup appears in place`, (await h1()) === "Before you start" && (await where()) === "/" + hash, await h1());
  await click("[data-do=camon-setup]");
  await click("[data-do=seen]");
  await click("[data-do=setup-done]");
  check(`${hash}: then the same letter`, (await where()) === "/" + hash && /X$/.test(await h1()), await h1());
}
await go("#/letter/x", FIRST);
await click("[data-do=nocam]");
check("going on without the camera stays on the letter", (await h1()) === "Letter X" && (await text(".cam-state h2")) === "Camera off", await h1());

console.log("\n-- bad addresses");
await s.run(`(()=>{${RET};save();return 1})()`);
for (const [from, to] of [["#/letter", "#/course"], ["#/letter/1", "#/course"], ["#/letter/xx", "#/course"], ["#/letter/__proto__", "#/course"], ["#/letter/constructor/recall", "#/course"], ["#/letter/x/nope", "#/letter/x"], ["#/letter/x/recall/more", "#/letter/x"]]) {
  await go(from);
  check(`${from} goes to ${to}`, (await where()) === "/" + to, await where());
}

console.log("\n-- phone");
await s.view(390, 844, 1, true);
await s.send("Page.navigate", { url: s.url });
await sleep(900);
await go("#/letter/x");
check("looking shows the drawing, the laptop note and the alphabet line", (await s.run("!!document.querySelector('.ref .hand') && !!document.querySelector('.laptop-note')")) && (await text(".whole a")) === "Continue learning");
check("with no way to a view without looking", !(await s.run("!!document.querySelector('a[href$=\"/recall\"]')")));
await go("#/letter/x/recall");
check("the recall address goes back to looking", (await where()) === "/#/letter/x", await where());
await go("#/letter/j");
await click("[data-do=self]");
check("J can still be marked, then retried", same(await choices(), ["Retry after looking|BUTTON|primary"]), await choices());
check("nothing scrolls sideways", await s.run("document.documentElement.scrollWidth<=innerWidth"));

check("no script errors", !s.errors.length, s.errors.join(" | "));
await finish();
