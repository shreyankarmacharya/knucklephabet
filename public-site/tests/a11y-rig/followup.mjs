// Regression checks for bugs fixed after a second QA pass on 2026-12-16, with the variations found while fixing them.
// Each section names the behaviour it protects. Needs `npm run build:test` first. Point RIG_DIST at an older build to
// watch them fail there. Run only some sections by words in their names: `node followup.mjs reminder "another tab"`.
import { FAKE_CAMERA, FIRST, launch, network, NOCAM, RET, sleep, suite } from "./lib.mjs";

const KEY = "knucklephabet";
const only = process.argv.slice(2);

const { check, fail, finish, sessions } = suite();

// With the pretend camera on and ready.
const CAMON = (marks, name, more = "") => NOCAM(marks, name, more).replace("S.nocam=true", "S.nocam=false").replace("camStarted=false", "camStarted=true");
const STILL = [..."abcdefghiklmnopqrstuvwxy"];
const hashOf = (l) => `'#/sign/'+lessonOf('${l}')+'/'+D.LESSONS[lessonOf('${l}')].indexOf('${l}')`;

function helpers(s, real) {
  s.until = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await s.run(`!!(${expr})`)) return true; await sleep(120); } return false; };
  // Moves the way a link does, and waits for any redirect the screen makes.
  s.nav = async (hash) => {
    await s.run(`(()=>{if(location.hash===${JSON.stringify(hash)})paint();else location.hash=${JSON.stringify(hash)};return 1})()`);
    await sleep(300);
  };
  s.navExpr = async (expr) => { await s.run(`(()=>{location.hash=${expr};return 1})()`); await sleep(300); };
  // Sets the learner up, then opens a screen. Going through Home first starts any quiz fresh.
  s.go = async (hash, pre = RET, { intro = false } = {}) => {
    await s.run(`(()=>{location.hash='#/';paint();${pre};save();return 1})()`);
    await sleep(150);
    await s.run(`(()=>{if(location.hash===${JSON.stringify(hash)})paint();else location.hash=${JSON.stringify(hash)};return 1})()`);
    await sleep(300);
    if (!intro) await s.begin();
  };
  s.begin = async () => { await s.run(`(()=>{if(location.hash.startsWith('#/test/')&&window.Q&&Q.i===0&&!Q.begun)ACTIONS.begin();return 1})()`); await sleep(100); };
  s.typeInto = async (sel, text) => {
    await s.run(`(()=>{const el=document.querySelector(${JSON.stringify(sel)});el.focus();el.select();return 1})()`);
    await s.send("Input.insertText", { text });
    await sleep(100);
  };
  s.submit = async (sel) => { await s.run(`document.querySelector(${JSON.stringify(sel)}).requestSubmit()`); await sleep(250); };
  s.click = async (sel) => { await s.run(`document.querySelector(${JSON.stringify(sel)}).click()`); await sleep(200); };
  s.text = (sel) => s.run(`(document.querySelector(${JSON.stringify(sel)})?.textContent??'').replace(/\\s+/g,' ').trim()`);
  s.h1 = () => s.text("main h1");
  s.stored = () => s.run(`JSON.parse(localStorage.getItem('${KEY}')||'null')`);
  s.strip = () => s.run(`[...document.querySelectorAll('.word-strip a, .spelled li')].map(a=>a.textContent.trim()).join('')`);
  s.load = async (hash = "") => { await s.send("Page.navigate", { url: s.url + (real ? "?camera=real" : "") + hash }); await sleep(1000); };
  return s;
}

async function open({ args = [], w = 1280, h = 800, mobile = false, real = false, scheme = "light", before = "" } = {}) {
  const s = await launch({ args });
  sessions.push(s);
  await s.view(w, h, 1, mobile);
  await s.media({ scheme });
  if (before) await s.send("Page.addScriptToEvaluateOnNewDocument", { source: before });
  helpers(s, real);
  await s.load();
  s.second = async (hash = "") => {
    const t = await s.tab();
    sessions.push(t);
    await t.send("Runtime.enable");
    await t.send("Page.enable");
    await t.view(w, h, 1, mobile);
    helpers(t, real);
    await t.load(hash);
    return t;
  };
  return s;
}
const section = async (name, fn) => {
  if (only.length && !only.some((word) => name.toLowerCase().includes(word.toLowerCase()))) return;
  console.log(`\n-- ${name}`);
  try { await fn(); } catch (e) { fail(); console.log(`FAIL  ${name} threw: ${e.message}`); }
};

// A clock the page reads, moved by the test, for midnight and other dates.
const CLOCK = `(()=>{if(window.__real)return 1;const R=Date;window.__real=R;window.__off=0;class F extends R{constructor(...a){if(a.length)super(...a);else super(R.now()+window.__off)}static now(){return R.now()+window.__off}}window.Date=F;return 1})()`;
const setClock = (s, y, mo, d, hh, mm) => s.run(`(()=>{window.__off=new window.__real(${y},${mo - 1},${d},${hh},${mm}).getTime()-window.__real.now();return 1})()`);
// Downloads are caught instead of saved, so the calendar file can be read.
const CATCH_FILES = `(()=>{window.__files=[];URL.createObjectURL=(b)=>{window.__files.push(b);return 'blob:caught'};URL.revokeObjectURL=()=>{};return 1})()`;
const lastFile = (s) => s.run(`window.__files.length?window.__files.at(-1).text():''`);
// The page after finishing a one-letter name quiz without the camera, with a reminder offered.
async function resultWithReminder(s, name = "B") {
  await s.go("#/test/name", NOCAM("{b:'self'}", name, "S.reminderOffered=false;"));
  await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`);
  await sleep(250);
}
const contrast = `(fg,bg)=>{const p=(c)=>c.match(/[\\d.]+/g).slice(0,3).map(Number).map((v)=>{v/=255;return v<=0.03928?v/12.92:((v+0.055)/1.055)**2.4});const L=(c)=>{const [r,g,b]=p(c);return 0.2126*r+0.7152*g+0.0722*b};const a=L(fg),b=L(bg);return Math.round(((Math.max(a,b)+0.05)/(Math.min(a,b)+0.05))*100)/100}`;

// ---------------------------------------------------------------- pretend camera, one tab
{
  const s = await open();

  await section("the next-day warm-up finishes the letter it promised to", async () => {
    await s.go("#/", CAMON("{a:'self',b:'self',c:'self',d:'self',g:'once'}", "Gg", "S.days={g:new Date(Date.now()-864e5).toLocaleDateString('en-CA')};"));
    await s.nav("#/warm/review");
    const order = await s.run(`Q?Q.order.join(''):''`);
    check("G, passed once yesterday, is in the warm-up", order.includes("g"), order);
    check("and comes first", order[0] === "g", order);
    // Pass G with the pretend camera: on a later day, that makes it learned.
    for (let k = 0; k < 8 && (await s.run(`T.letter`)) !== "g"; k++) { await s.run(`ACTIONS.skip()`); await sleep(50); }
    if ((await s.run(`T.letter`)) === "g") { await s.run(`ACTIONS.sign()`); await sleep(2400); }
    check("the second pass on a later day makes G learned", (await s.run(`S.marks.g`)) === "learned", await s.run(`S.marks.g`));
    // A whole alphabet self-checked: each warm-up moves on to letters practised longest ago.
    await s.go("#/", NOCAM(`{${STILL.map((l) => `${l}:'self'`).join(",")}}`, "Sam", "S.seen={};"));
    const seenSets = [];
    for (let round = 0; round < 3; round++) {
      await s.nav("#/warm/review");
      if (round) { await s.run(`ACTIONS.restart()`); await sleep(100); }
      const asked = await s.run(`Q.order.join('')`);
      seenSets.push(asked);
      for (let k = 0; k < asked.length; k++) { await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(30); }
      await s.nav("#/");
    }
    const all = seenSets.join("");
    check("three warm-ups in a row ask twelve different letters", new Set(all).size === all.length && all.length === 12, seenSets);
  });

  await section("the preview shows the whole frame the reader sees", async () => {
    const fit = await s.run(`(()=>{const d=document.createElement('div');d.className='mirror';d.innerHTML='<div class="live-slot"><canvas></canvas></div>';document.body.append(d);const f=getComputedStyle(d.querySelector('canvas')).objectFit;d.remove();return f})()`);
    check("the live picture is never cropped", fit === "contain", fit);
  });

  await section("Back opens the earlier lesson with its own name", async () => {
    await s.go("#/", NOCAM("{}", ""));
    await s.typeInto("#name", "Mia"); await s.click("#go");
    await s.click('[data-k="next"]');
    check("Mia's second step is I", (await s.h1()) === "Letter I", await s.h1());
    const miaHash = await s.run(`location.hash`);
    await s.click('nav a[href="#/"]');
    await s.typeInto("#name", "Joe"); await s.click("#go");
    check("Joe starts", (await s.h1()) === "Letter J", await s.h1());
    await s.run(`history.back()`); await sleep(300); await s.run(`history.back()`); await sleep(400);
    check("Back twice shows I in MIA again", (await s.h1()) === "Letter I" && (await s.strip()) === "MIA", [await s.run(`location.hash`), await s.h1(), await s.strip()]);
    await s.run(`history.forward()`); await sleep(300); await s.run(`history.back()`); await sleep(400);
    check("and still after Forward and Back", (await s.h1()) === "Letter I" && (await s.strip()) === "MIA", await s.strip());
    check("the address names the name", /name-mia/.test(miaHash), miaHash);
  });

  await section("a name tile opened in a new tab opens the typed name", async () => {
    await s.go("#/", NOCAM("{}", "Joe"));
    await s.typeInto("#name", "Nina");
    const go = await s.run(`document.getElementById('go').getAttribute('href')`);
    const tile = await s.run(`document.querySelectorAll('#strip a')[1].getAttribute('href')`);
    check("Sign it with me opens Nina, before it is sent", go === "#/sign/name-nina/0", go);
    check("the I tile opens I of Nina", tile === "#/sign/name-nina/1", tile);
    const t = await s.second(tile);
    check("the new tab shows I in NINA", (await t.h1()) === "Letter I" && (await t.strip()) === "NINA", [await t.h1(), await t.strip()]);
    check("the first tab still has Nina typed, unsent", (await s.run(`document.getElementById('name').value`)) === "Nina" && (await s.run(`S.name`)) === "Joe");
    t.close();
    // A first visit: the new tab goes through setup, then reaches the name.
    const f = await open();
    await f.go("#/", FIRST);
    await f.typeInto("#name", "Nina");
    const fgo = await f.run(`document.getElementById('go').getAttribute('href')`);
    const t2 = await f.second(fgo);
    check("a fresh new tab asks for setup first", !!(await t2.run(`document.querySelector('.setup')`)));
    await t2.run(`ACTIONS.nocam()`); await sleep(300);
    check("and then opens N of NINA, not a blank name form", (await t2.h1()) === "Letter N" && (await t2.strip()) === "NINA", [await t2.h1(), await t2.run(`location.hash`)]);
    f.close();
  });

  await section("double letters are paired, and the cue is only on a double", async () => {
    const tip = () => s.run(`/Double letters/.test(document.querySelector('.say')?.textContent??'')`);
    await s.go("#/sign/name/0", NOCAM("{}", "Bobby"));
    check("BOBBY step 1 (B) has no double cue", !(await tip()));
    await s.nav((await s.run(`location.hash`)).replace(/\/0$/, "/2"));
    check("BOBBY step 3 (BB) has the cue", await tip(), await s.h1());
    await s.go("#/sign/name/0", NOCAM("{}", "Aaa"));
    check("AAA is a double and a single: two steps", (await s.strip()) === "AA", await s.strip());
    check("AAA step 1 (AA) has the cue", await tip());
    await s.nav((await s.run(`location.hash`)).replace(/\/0$/, "/1"));
    check("AAA step 2 (A) has none", !(await tip()));
    await s.go("#/sign/name/2", NOCAM("{}", "Aabba"));
    check("AABBA's last A has no cue", !(await tip()), await s.run(`location.hash`));
    await s.go("#/test/name", NOCAM("{}", "Aaa"));
    check("the AAA quiz calls the first step a double", /Double A/.test(await s.text(".hush")), await s.text(".hush"));
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(100);
    check("and the second a single", !/Double/.test(await s.text(".hush")), await s.text(".hush"));
    await s.go("#/", NOCAM("{}", ""));
    await s.typeInto("#name", "Aaa");
    const notes = await s.run(`[...document.querySelectorAll('#strip .col > span:last-child')].map(x=>x.textContent).join('|')`);
    check("the home strip calls only the second A a double", notes.split("|").map((n) => /Double/.test(n)).join() === "false,true,false", notes);
  });

  await section("a result never says a learned or self-checked letter must wait", async () => {
    await s.go("#/test/name", CAMON("{}", "Gjgjg"));
    const step = async () => {
      const l = await s.run(`T.letter`);
      return l;
    };
    await step();
    await s.run(`ACTIONS.sign()`); await sleep(2300); await s.run(`ACTIONS.next()`);
    await s.run(`ACTIONS.drew();ACTIONS.next()`);
    await s.run(`ACTIONS.sign()`); await sleep(2300); await s.run(`ACTIONS.next()`);
    await s.run(`ACTIONS.drew();ACTIONS.next()`);
    await s.run(`ACTIONS.nocam();ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(250);
    const text = await s.text("main");
    check("G is self-checked", (await s.run(`S.marks.g`)) === "self", await s.run(`S.marks.g`));
    check("and the result does not say G will count later", !/G will count as learned/.test(text), text.slice(0, 200));
  });

  await section("a reminder is only offered when there is a warm-up to do", async () => {
    await s.go("#/test/name", NOCAM("{}", "Jz", "S.reminderOffered=false;"));
    await s.run(`ACTIONS.drew();ACTIONS.next();ACTIONS.drew();ACTIONS.next()`); await sleep(250);
    check("after only J and Z, no reminder", !(await s.run(`document.querySelector('details.remind')`)));
    await s.go("#/test/name", NOCAM("{}", "A", "S.reminderOffered=false;"));
    await s.run(`ACTIONS.skip()`); await sleep(250);
    check("after skipping the only letter, no reminder", !(await s.run(`document.querySelector('details.remind')`)));
    await resultWithReminder(s);
    check("after checking B, the reminder is offered", !!(await s.run(`document.querySelector('details.remind')`)));
  });

  await section("the quiz never promises camera checks for J and Z", async () => {
    await s.go("#/test/name", CAMON("{}", "Jz"), { intro: true });
    const lead = await s.text(".setup .lead");
    check("a J and Z quiz says the learner marks them", !/camera checks each one/i.test(lead) && /drawn in the air/.test(lead), lead);
    await s.go("#/test/name", CAMON("{}", "Jo"), { intro: true });
    const mixed = await s.text(".setup .lead");
    check("a J and O quiz names J as the exception", /except J/.test(mixed), mixed);
    await s.go("#/sign/name/2", CAMON("{}", "Jazz"));
    const say = await s.text(".say");
    check("JAZZ's double Z cue says nothing about the camera", /Double Z: draw it twice/.test(say) && !/camera counts/.test(say), say);
    await s.go("#/test/name", CAMON("{}", "Jazz"));
    await s.run(`ACTIONS.drew();ACTIONS.next();ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(100);
    check("the quiz says the Z is a double", /Double Z/.test(await s.text(".quiz")), await s.text(".quiz"));
  });

  await section("after every lesson, a warm-up does not send the learner to Lesson 1", async () => {
    await s.go("#/", NOCAM(`{${STILL.map((l) => `${l}:'self'`).join(",")},j:'self',z:'self'}`, "Sam"));
    await s.nav("#/warm/review");
    const n = await s.run(`Q.order.length`);
    for (let k = 0; k < n; k++) await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`);
    await sleep(200);
    const first = await s.text(".done .actions .btn");
    check("the warm-up result offers Home, not Learn B, L and W", first === "Back home", first);
    await s.go("#/test/7", NOCAM(`{${STILL.map((l) => `${l}:'self'`).join(",")},j:'self',z:'self'}`, "Sam"));
    const m = await s.run(`Q.order.length`);
    for (let k = 0; k < m; k++) await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`);
    await sleep(200);
    const last = await s.text(".done .actions .btn");
    check("so does the last lesson's quiz", last === "Back home", last);
  });

  await section("after a self-check, the page stops asking for it", async () => {
    await s.go("#/sign/0/0", NOCAM("{}", "Sam"));
    await s.run(`ACTIONS.self()`); await sleep(100);
    const you = await s.text(".you");
    check("the lesson says B was marked, and no longer asks", /You marked B yourself/.test(you) && !/mark it yourself/.test(you), you);
    await s.go("#/test/name", NOCAM("{}", "B"));
    await s.run(`ACTIONS.peek();ACTIONS.self()`); await sleep(100);
    const quiz = await s.text(".quiz");
    check("the quiz no longer says to check against the drawing", !/check yourself against the drawing/.test(quiz), quiz);
    await s.go("#/sign/7/1", CAMON("{}", "Sam"));
    check("P, hard to read, asks to be marked", /mark it yourself/.test(await s.text(".say")));
    await s.run(`ACTIONS.self()`); await sleep(100);
    check("and stops asking once it is", !/mark it yourself/.test(await s.text(".say")), await s.text(".say"));
    await s.go("#/sign/8/0", CAMON("{}", "Sam"));
    await s.run(`ACTIONS.motion('j')`); await sleep(100);
    const moving = await s.text(".you .moving p");
    check("a marked moving letter no longer says 'so you do'", !/so you do/.test(moving), moving);
    await s.go("#/compare/mnt/0", NOCAM("{}", "Sam"));
    await s.run(`ACTIONS.self()`); await sleep(100);
    check("a look-alike page says it was marked", /You marked M yourself/.test(await s.text(".you")), await s.text(".you"));
  });

  await section("holding Enter presses a button once", async () => {
    await s.go("#/test/name", NOCAM("{}", "Jzjz"));
    await s.run(`document.querySelector('[data-do=drew]').focus()`);
    await s.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
    for (let k = 0; k < 12; k++) {
      await s.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r", autoRepeat: true });
      await sleep(35);
    }
    await s.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await sleep(150);
    const q = await s.run(`({i:Q.i,how:JSON.stringify(Q.how)})`);
    check("only the first J was marked", q.i === 0 && q.how === '{"0":"self"}', q);
    await s.go("#/", RET);
    await s.typeInto("#another", "Christopher");
    await s.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
    for (let k = 0; k < 8; k++) { await s.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r", autoRepeat: true }); await sleep(35); }
    await s.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await sleep(200);
    check("a held Enter does not skip the 'press again' check on a shortened name", (await s.run(`location.hash`)) === "#/", await s.run(`location.hash`));
    await s.send("Input.dispatchKeyEvent", { type: "keyDown", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, text: "\r" });
    await s.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Enter", code: "Enter", windowsVirtualKeyCode: 13 });
    await sleep(300);
    check("a second, separate press goes on", /#\/sign\/name/.test(await s.run(`location.hash`)), await s.run(`location.hash`));
  });

  await section("a new view in a small window starts with its prompt in sight", async () => {
    const inView = (sel) => s.run(`(()=>{const e=document.querySelector(${JSON.stringify(sel)});if(!e)return 'missing';const r=e.getBoundingClientRect();return r.top>=-1&&r.bottom<=innerHeight+1})()`);
    await s.view(390, 350);
    await s.go("#/test/name", NOCAM("{}", "B"));
    await s.run(`scrollTo(0,document.documentElement.scrollHeight)`); await sleep(80);
    await s.click("[data-do=peek]"); await sleep(150);
    check("after showing the drawing, its heading is in view", await inView(".quiz h1"), await s.run(`[scrollY, document.querySelector('.quiz h1').getBoundingClientRect().top]`));
    check("and the B drawing starts in view", await s.run(`document.querySelector('.two figure:not(.mirror)').getBoundingClientRect().top < innerHeight`));
    await s.run(`scrollTo(0,document.documentElement.scrollHeight)`); await sleep(80);
    await s.click("[data-do=again]"); await sleep(150);
    check("after Try again, the prompt is in view", await inView(".quiz h1"), await s.h1());
    await s.view(320, 240);
    await s.go("#/test/name", NOCAM("{}", "B"), { intro: true });
    await s.run(`scrollTo(0,document.documentElement.scrollHeight)`); await sleep(80);
    await s.click("[data-do=begin]"); await sleep(150);
    check("at 320 by 240, Start shows the prompt", await inView(".quiz h1"), await s.run(`[scrollY, document.querySelector('.quiz h1')?.getBoundingClientRect().top]`));
    await s.view(1280, 800);
  });

  await section("long names fit a narrow window", async () => {
    for (const w of [320, 375]) {
      await s.view(w, 700);
      for (const name of ["Montgomery", "Wwwwwwwwww", "Wmwmwmwmwm"]) {
        await s.go("#/test/name", NOCAM("{}", name));
        await s.run(`Q.i=Q.order.length;paint()`); await sleep(150);
        const extra = await s.run(`document.documentElement.scrollWidth-innerWidth`);
        check(`${name} at ${w} px: no sideways scroll`, extra <= 0, extra);
      }
    }
    await s.view(320, 700);
    await s.go("#/me", RET);
    await s.run(`navigator.clipboard.writeText=()=>Promise.reject(new Error('no'))`);
    await s.typeInto("#friend-home", "Montgomery"); await s.submit("form.share");
    check("a long manual link fits too", (await s.run(`document.documentElement.scrollWidth-innerWidth`)) <= 0, await s.text("form.share .status"));
    await s.view(1280, 800);
  });

  await section("switching to touch and back keeps what was typed on a result", async () => {
    await resultWithReminder(s);
    await s.typeInto("#another", "Andy");
    await s.typeInto("#friend-home", "Beatrice");
    await s.run(`(()=>{document.querySelector('details.remind').open=true;const f=document.querySelector('form[data-form=remind]');f.elements.day.value='2027-04-30';f.elements.time.value='07:30';return 1})()`);
    await s.view(1280, 800, 1, true); await sleep(300);
    check("the touch screen shows the laptop notice", /Practice needs a laptop/.test(await s.h1()), await s.h1());
    await s.view(1280, 800, 1, false); await sleep(300);
    const kept = await s.run(`(()=>{const f=document.querySelector('form[data-form=remind]');return {a:document.querySelector('#another')?.value,b:document.querySelector('#friend-home')?.value,open:document.querySelector('details.remind')?.open,day:f?.elements.day.value,time:f?.elements.time.value}})()`);
    check("both names, the open reminder and its day and time are kept", kept.a === "Andy" && kept.b === "Beatrice" && kept.open === true && kept.day === "2027-04-30" && kept.time === "07:30", kept);
  });

  await section("a reminder keeps its day across midnight", async () => {
    await s.run(CLOCK); await s.run(CATCH_FILES);
    await setClock(s, 2026, 12, 16, 23, 58);
    await resultWithReminder(s);
    await s.run(`(()=>{document.querySelector('details.remind').open=true;const f=document.querySelector('form[data-form=remind]');f.elements.time.value='08:17';return f.elements.day.value})()`);
    const before = await s.run(`document.querySelector('form[data-form=remind]').elements.day.value`);
    await setClock(s, 2026, 12, 17, 0, 2);
    await s.run(`ACTIONS.handed()`); await sleep(100); await s.run(`paint()`); await sleep(100);
    const after = await s.run(`document.querySelector('form[data-form=remind]').elements.day.value`);
    check("the day stays December 17 after a hand change and a redraw", before === "2026-12-17" && after === "2026-12-17", [before, after]);
    await s.submit("form[data-form=remind]");
    const file = await lastFile(s);
    check("the file starts on December 17 at 08:17", /DTSTART:20261217T081700/.test(file), file.match(/DTSTART:\S+/)?.[0] ?? file.slice(0, 80));
    await s.run(`ACTIONS.handed()`);
    await setClock(s, 2026, 12, 16, 23, 58);
    await resultWithReminder(s);
    const t0 = await s.run(`document.querySelector('form[data-form=remind]').elements.time.value`);
    await setClock(s, 2026, 12, 17, 0, 2);
    await s.run(`paint()`); await sleep(100);
    const t1 = await s.run(`document.querySelector('form[data-form=remind]').elements.time.value`);
    check("an untouched suggested time stays put too", t0 === "23:58" && t1 === "23:58", [t0, t1]);
    await s.run(`window.__off=0`);
  });

  await section("a reminder never ends inside the skipped spring hour", async () => {
    await s.send("Emulation.setTimezoneOverride", { timezoneId: "America/New_York" });
    await s.load(); await s.run(CATCH_FILES);
    await resultWithReminder(s);
    await s.run(`(()=>{const f=document.querySelector('form[data-form=remind]');f.elements.day.value='2027-03-14';f.elements.time.value='01:55';return 1})()`);
    await s.submit("form[data-form=remind]");
    const file = await lastFile(s);
    check("01:55 on March 14, 2027 ends at 03:10", /DTSTART:20270314T015500/.test(file) && /DTEND:20270314T031000/.test(file), file.match(/DT(START|END):\S+/g));
    await s.send("Emulation.setTimezoneOverride", { timezoneId: "" });
    await s.load();
  });

  await section("a slow copy never pairs one name with another's link", async () => {
    for (const page of ["#/me", "#/"]) {
      await s.go(page, RET);
      await s.run(`navigator.clipboard.writeText=(t)=>new Promise((res,rej)=>setTimeout(()=>{window.__copied=t;window.__fail?rej(new Error('no')):res()},700))`);
      await s.run(`window.__fail=true`);
      await s.typeInto("#friend-home", "Amal"); await s.submit("form.share");
      await s.typeInto("#friend-home", "Leah"); await sleep(900);
      const failed = await s.text("form.share .status");
      check(`${page}: a failed copy for Amal shows nothing under Leah`, !/amal/.test(failed), failed);
      await s.run(`window.__fail=false`);
      await s.typeInto("#friend-home", "Jane"); await s.submit("form.share");
      await s.typeInto("#friend-home", "Dean"); await sleep(900);
      const done = await s.text("form.share .status");
      check(`${page}: a copy of Jane's link says nothing under Dean`, !/copied/i.test(done), done);
      await s.typeInto("#friend-home", "Jane"); await s.submit("form.share"); await sleep(900);
      check(`${page}: an unchanged name still hears it was copied`, /copied/i.test(await s.text("form.share .status")));
    }
  });

  await section("changing hands keeps a manual link and a 'press again'", async () => {
    await s.go("#/me", RET);
    await s.run(`navigator.clipboard.writeText=()=>Promise.reject(new Error('no'))`);
    await s.typeInto("#another", "Émilie"); await s.submit("form.card[data-form=spell]");
    await s.typeInto("#friend-home", "Josie"); await s.submit("form.share");
    const said = await s.text("form.share .status");
    await s.run(`ACTIONS.handed()`); await sleep(100);
    check("the manual link stays after a hand change", (await s.text("form.share .status")) === said && /josie/.test(said), said);
    await s.run(`paint()`); await sleep(100);
    check("and after any redraw", (await s.text("form.share .status")) === said);
    check("so does the 'press again' message", /Press Sign it again/.test(await s.text("form.card[data-form=spell] .status")));
    await s.submit("form.card[data-form=spell]");
    check("and the second press starts the lesson", /#\/sign\/name/.test(await s.run(`location.hash`)), await s.run(`location.hash`));
    await s.run(`ACTIONS.handed()`);
  });

  await section("a camera error is readable in light mode", async () => {
    await s.go("#/sign/0/0", RET + "CAM='failed';");
    await s.run(`live.message='Could not start video source';paint()`); await sleep(100);
    const ratio = await s.run(`(${contrast})(getComputedStyle(document.querySelector('.you .cam-state .detail')).color,getComputedStyle(document.querySelector('.you')).backgroundColor)`);
    check("the detail line is at least 4.5 to 1", ratio >= 4.5, ratio);
    await s.run(`live.message='';CAM='ready';paint()`);
  });

  await section("a far-off year never makes a broken calendar file", async () => {
    await s.run(CATCH_FILES);
    await resultWithReminder(s);
    const max = await s.run(`document.querySelector('form[data-form=remind]').elements.day.max`);
    check("the day box has a latest day", /^\d{4}-\d{2}-\d{2}$/.test(max), max);
    await s.run(`(()=>{const f=document.querySelector('form[data-form=remind]');f.elements.day.value='275760-09-13';f.elements.time.value='00:00';f.noValidate=true;return 1})()`);
    await s.submit("form[data-form=remind]");
    const status = await s.text("form[data-form=remind] .status");
    check("year 275760 is refused with a reason", /within the next year/.test(status), status);
    check("and nothing is downloaded", (await s.run(`window.__files.length`)) === 0);
    await s.run(`(()=>{const f=document.querySelector('form[data-form=remind]');f.elements.day.value='2027-09-13';f.elements.time.value='00:00';return 1})()`);
    await s.submit("form[data-form=remind]");
    check("a date next year still works", /DTEND:20270913T001500/.test(await lastFile(s)));
  });

  await section("a lesson with no still letters has no quiz", async () => {
    await s.go("#/test/8", RET);
    check("#/test/8 goes to the hands, not a B quiz", (await s.run(`location.hash`)) === "#/course", await s.run(`location.hash`));
    check("and B is not marked", (await s.run(`S.marks.b`)) === "learned");
  });

  await section("a name typed into the address is read as the name box reads it", async () => {
    await s.go("#/", RET);
    await s.nav("#/spell/Zo%C3%AB");
    check("Zoë starts a ZOE lesson", (await s.strip()) === "ZOE", [await s.run(`location.hash`), await s.strip()]);
    await s.nav("#/spell/%F0%9F%91%8D");
    check("an emoji goes Home, not to an F and D lesson", (await s.run(`location.hash`)) === "#/", await s.run(`location.hash`));
    await s.nav("#/sign/name-Zo%C3%AB/1");
    check("a hand-typed name lesson is put in plain letters", (await s.run(`location.hash`)) === "#/sign/name-zoe/1", await s.run(`location.hash`));
    await s.nav("#/spell/%E0%A4");
    check("a broken escape goes Home", (await s.run(`location.hash`)) === "#/", await s.run(`location.hash`));
    await s.nav("#/hi/Zo%C3%AB");
    check("an invitation for Zoë shows ZOE", /ZOE/.test(await s.text(".giant-name")));
  });

  await section("progress saved by the earlier version still loads, and old addresses still work", async () => {
    const old = { marks: { b: "learned", a: "once", m: "self" }, name: "Sam", theme: "dark", left: true, setup: true, nocam: false, days: { a: "2026-12-15" }, spacingSeen: true, reminderOffered: true };
    await s.run(`localStorage.setItem('${KEY}',${JSON.stringify(JSON.stringify(old))})`);
    await s.load();
    const got = await s.run(`({marks:S.marks,name:S.name,left:document.documentElement.classList.contains('left'),scheme:document.documentElement.style.colorScheme,h1:document.querySelector('main h1')?.textContent})`);
    check("the old save loads: marks, name, hand and theme", JSON.stringify(got.marks) === JSON.stringify(old.marks) && got.name === "Sam" && got.left && got.scheme === "dark", got);
    await s.navExpr(hashOf("c"));
    await s.run(`ACTIONS.nocam();ACTIONS.self()`); await sleep(100);
    const saved = await s.stored();
    check("a new mark keeps everything the old save held", saved.marks.c === "self" && saved.marks.b === "learned" && saved.marks.a === "once" && saved.days.a === "2026-12-15" && saved.left === true && saved.theme === "dark", saved);
    await s.nav("#/sign/name/1");
    check("an old name address opens the saved name", (await s.run(`location.hash`)) === "#/sign/name-sam/1", await s.run(`location.hash`));
    await s.nav("#/test/name");
    check("so does an old name quiz address", (await s.run(`location.hash`)) === "#/test/name-sam", await s.run(`location.hash`));
    await s.run(`localStorage.setItem('${KEY}','not json')`);
    await s.load();
    check("an unreadable save opens as a first visit without errors", (await s.h1()) === "What's your name?" && !s.errors.length, [await s.h1(), s.errors]);
    await s.run(`localStorage.setItem('${KEY}',JSON.stringify({marks:{b:'great',c:'self',zz:'self'},name:'Ann',theme:'purple',days:{c:'yesterday'}}))`);
    await s.load();
    check("junk in a save is dropped, the rest kept", (await s.run(`JSON.stringify(S.marks)+S.theme+S.name`)) === '{"c":"self"}systemAnn', await s.run(`JSON.stringify(S)`));
  });

  check("no script errors in the one-tab pass", !s.errors.length, s.errors);
  s.close();
}

// ---------------------------------------------------------------- pretend camera, two tabs
{
  await section("clearing browser data is final, even with an old tab open", async () => {
    const s = await open();
    await s.go("#/me", NOCAM("{m:'self'}", "Maya"));
    await s.send("Storage.clearDataForOrigin", { origin: s.url.replace(/\/$/, ""), storageTypes: "local_storage" });
    check("the saved record is gone", (await s.stored()) === null);
    const fresh = await s.second();
    check("a new tab shows a first visit", (await fresh.h1()) === "What's your name?", await fresh.h1());
    fresh.close();
    await s.click('nav a[href="#/course"]');
    const after = await s.stored();
    check("opening All 26 in the old tab does not bring Maya back", !after || (after.name !== "Maya" && !after.marks.m), after);
    check("the old tab no longer holds Maya either", (await s.run(`S.name`)) === "" && !(await s.run(`S.marks.m`)), await s.run(`JSON.stringify(S)`));
    await s.navExpr(hashOf("b"));
    check("a lesson in the old tab starts with setup, like any first visit", !!(await s.run(`document.querySelector('.setup')`)));
    await s.run(`ACTIONS.nocam()`); await sleep(100);
    await s.run(`ACTIONS.self()`); await sleep(100);
    const marked = await s.stored();
    check("a new mark in the old tab saves only itself", marked && marked.marks.b === "self" && !marked.marks.m && marked.name === "", marked);
    await s.load();
    check("and a reload agrees", (await s.run(`S.name`)) === "" && !(await s.run(`S.marks.m`)));
    // Two tabs both notice the same clear, then one saves: the other must not wipe that save.
    await s.go("#/me", NOCAM("{m:'self'}", "Maya"));
    const both = await s.second("#/me");
    // Removed from the first tab: the second hears of it at once, the first notices only when it next moves. Neither may
    // wipe out what the other saves after it.
    await s.run(`localStorage.removeItem('${KEY}')`); await sleep(300);
    await s.click('nav a[href="#/course"]');
    await both.navExpr(hashOf("c")); await both.run(`ACTIONS.nocam();ACTIONS.self()`); await sleep(500);
    await s.click('nav a[href="#/"]'); await sleep(300);
    const kept = await s.stored();
    check("when both tabs noticed the clear, a save in one survives the other", kept?.marks?.c === "self" && !kept?.marks?.m, kept);
    check("and the other tab now holds it", (await s.run(`S.marks.c`)) === "self");
    both.close();
    // Cleared by another tab, which tells this one at once.
    await s.go("#/me", NOCAM("{m:'self'}", "Maya"));
    const other = await s.second("#/course");
    await other.run(`localStorage.clear()`); await sleep(300);
    await s.click('nav a[href="#/course"]');
    check("cleared from another tab: nothing comes back", !(await s.stored())?.marks?.m && (await s.run(`S.name`)) === "", await s.stored());
    other.close();
    // A tab that noticed the clear holds nothing saved, and the first thing a new tab saves must survive it.
    await s.go("#/me", NOCAM("{m:'self'}", "Maya"));
    await s.send("Storage.clearDataForOrigin", { origin: s.url.replace(/\/$/, ""), storageTypes: "local_storage" }); await sleep(300);
    const newer = await s.second("#/");
    await newer.typeInto("#name", "Ivy"); await newer.click("#go"); await sleep(400);
    check("after a clear, a new tab's first name survives the tab that noticed the clear", (await s.stored())?.name === "Ivy", await s.stored());
    await newer.run(`ACTIONS.nocam()`); await sleep(400);
    check("so does its camera choice", (await s.stored())?.setup === true && (await newer.run(`S.setup`)) === true, await s.stored());
    check("and the noticing tab takes both in", (await s.run(`S.name`)) === "Ivy" && (await s.run(`S.setup`)) === true);
    newer.close();
    s.close();
    // A tab in the back-forward cache when browser data is cleared, or one that noticed the clear before it was cached.
    // Coming back, it must neither bring the old progress back nor erase what a new tab saved meanwhile. Chrome drops a
    // cached page when data is cleared under it, so a tab that missed the clear is made here by holding back its storage
    // events, and then shown again the way the cache shows it.
    // Chrome keeps a page in its cache only when it can spare it, so the real-cache case is tried up to three times
    // before it counts as not reached. The checks of what the tabs hold run on the attempt that was cached.
    for (const noticed of [false, true]) {
      const when = noticed ? "noticed the clear" : "missed the clear";
      const reasons = [];
      for (let attempt = 0; attempt < (noticed ? 3 : 1); attempt++) {
        // Registered before the page's own listeners, so holding events back works whatever order the browser calls them in.
        const a = await open({ before: `addEventListener('pageshow',(e)=>{window.__cached=e.persisted});for(const n of ['storage','visibilitychange'])addEventListener(n,(e)=>{if(window.__deaf)e.stopImmediatePropagation()},true)` });
        const clear = () => a.send("Storage.clearDataForOrigin", { origin: a.url.replace(/\/$/, ""), storageTypes: "local_storage" });
        a.on("Page.backForwardCacheNotUsed", (p) => reasons.push(...(p.notRestoredExplanations ?? []).map((x) => x.reason)));
        await a.go("#/me", NOCAM("{m:'self',b:'self'}", "Maya"));
        if (noticed) {
          await clear(); await sleep(300);
          await a.send("Page.navigate", { url: a.url.replace("127.0.0.1", "localhost") }); await sleep(900);
        } else {
          await a.run(`window.__deaf=true`);
          await clear(); await sleep(300);
        }
        const b = await a.second("#/");
        await b.typeInto("#name", "Ivy"); await b.click("#go"); await sleep(300);
        await b.run(`ACTIONS.nocam()`); await sleep(150); await b.run(`ACTIONS.self()`); await sleep(300);
        if (noticed) {
          const { result } = await a.send("Page.getNavigationHistory");
          await a.send("Page.navigateToHistoryEntry", { entryId: result.entries[result.currentIndex - 1].id }); await sleep(1200);
          const cached = (await a.run(`window.__cached`)) === true;
          if (!cached && attempt < 2) { b.close(); a.close(); continue; }
          check("the old tab that noticed the clear came back from the cache", cached, { attempts: attempt + 1, reasons });
        } else {
          check("the old tab that missed the clear still holds Maya", (await a.run(`S.name`)) === "Maya");
          await a.run(`(()=>{window.__deaf=false;dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}));return 1})()`); await sleep(300);
        }
        const kept = await b.stored();
        check(`${when}: Maya's progress stays gone`, kept?.name !== "Maya" && !kept?.marks?.m && !kept?.marks?.b, kept);
        check(`${when}: Ivy's name, setup and I are kept`, kept?.name === "Ivy" && kept?.setup === true && kept?.marks?.i === "self", kept);
        check(`${when}: the old tab now holds Ivy's progress`, (await a.run(`S.name`)) === "Ivy" && (await a.run(`S.marks.i`)) === "self" && !(await a.run(`S.marks.m`)));
        b.close(); a.close();
        break;
      }
    }
  });

  await section("a second tab never changes the name another tab is learning", async () => {
    const s = await open();
    await s.go("#/sign/name/1", NOCAM("{}", "Mia"));
    check("tab 1 is on I in MIA", (await s.h1()) === "Letter I" && (await s.strip()) === "MIA");
    const t = await s.second("#/");
    await t.typeInto("#name", "Joe"); await t.submit("form[data-form=spell]");
    check("tab 2 starts Joe", (await t.h1()) === "Letter J", await t.h1());
    await sleep(300);
    check("tab 1 still shows I in MIA", (await s.h1()) === "Letter I" && (await s.strip()) === "MIA", [await s.h1(), await s.strip()]);
    await s.run(`paint()`); await sleep(100);
    check("even after a redraw", (await s.h1()) === "Letter I" && (await s.strip()) === "MIA");
    await s.nav("#/test/name");
    await s.begin();
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(100);
    const before = await s.run(`document.querySelector('.spelled')?.getAttribute('aria-label')`);
    await t.nav("#/name"); await t.typeInto("#name", "Alex"); await t.submit("form[data-form=spell]");
    await sleep(300);
    const after = await s.run(`document.querySelector('.spelled')?.getAttribute('aria-label')`);
    check("tab 1's Joe quiz stays on its second letter", /JOE, letter 2/.test(before ?? "") && after === before, [before, after]);
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next();ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(150);
    check("and finishes as JOE", /JOE/.test(await s.text("main")), (await s.text("main")).slice(0, 80));
    t.close(); s.close();
    // A first visit typing a name, while another tab saves a first letter.
    const f = await open();
    await f.go("#/", FIRST.replace("S.setup=false", "S.setup=true"));
    await f.typeInto("#name", "Mari");
    const g = await f.second("#/sign/0/0");
    await g.run(`ACTIONS.nocam();ACTIONS.self()`); await sleep(400);
    await f.send("Input.insertText", { text: "na" }); await sleep(100);
    check("the name box is still there with Marina", (await f.run(`document.getElementById('name')?.value`)) === "Marina", await f.h1());
    await f.run(`paint()`); await sleep(100);
    check("and after a redraw, still typing in it", (await f.run(`document.getElementById('name')?.value`)) === "Marina" && (await f.run(`document.activeElement.id`)) === "name");
    f.close();
  });

  await section("a new quiz never opens with an earlier quiz's drawing shown", async () => {
    const s = await open();
    await s.go("#/test/name", NOCAM("{}", "Anna"));
    await s.run(`ACTIONS.peek()`); await sleep(100);
    check("Anna's A is revealed", /Compare your A/.test(await s.h1()));
    const t = await s.second("#/");
    await t.typeInto("#name", "Alex"); await t.submit("form[data-form=spell]");
    await sleep(300);
    // The report's steps: the first tab stays where it is and presses Start.
    await s.run(`ACTIONS.begin()`); await sleep(150);
    const label = await s.run(`document.querySelector('.spelled')?.getAttribute('aria-label')??''`);
    check("tab 1 is still in its own Anna quiz, not an Alex quiz opened with A shown", /ANNA/.test(label), [label, await s.h1()]);
    await s.nav("#/"); await s.nav("#/test/name"); await s.begin();
    check("the Alex quiz opens on A with the drawing hidden", /Sign the letter\s*A/.test(await s.h1()), await s.h1());
    await s.go("#/test/name", NOCAM("{}", "Rosa"));
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next();ACTIONS.peek()`); await sleep(100);
    await t.nav("#/name"); await t.typeInto("#name", "Roma"); await t.submit("form[data-form=spell]");
    await sleep(300);
    await s.run(`ACTIONS.begin()`); await sleep(150);
    check("tab 1 stays in Rosa at O", /ROSA, letter 2/.test(await s.run(`document.querySelector('.spelled')?.getAttribute('aria-label')??''`)));
    await s.nav("#/"); await s.nav("#/test/name"); await s.begin();
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(100);
    check("Roma's O is hidden, though Rosa's O was shown", /Sign the letter\s*O/.test(await s.h1()), await s.h1());
    await s.go("#/test/name", NOCAM("{}", "Anna"));
    await s.run(`ACTIONS.peek();ACTIONS.restart()`); await sleep(100); await s.begin();
    check("Once more starts hidden too", /Sign the letter\s*A/.test(await s.h1()), await s.h1());
    t.close(); s.close();
  });

  await section("two tabs saving at the same instant keep both marks", async () => {
    const s = await open();
    await s.go("#/", NOCAM("{}", "Sam"));
    const t = await s.second();
    for (let k = 0; k < 24; k += 2) {
      const [a, b] = [STILL[k], STILL[k + 1]];
      await s.navExpr(hashOf(a)); await t.navExpr(hashOf(b));
      const at = Date.now() + 400;
      await Promise.all([s.run(`setTimeout(()=>ACTIONS.self(),${at}-Date.now())`), t.run(`setTimeout(()=>ACTIONS.self(),${at}-Date.now())`)]);
      await sleep(600);
    }
    await sleep(800);
    const third = await s.second("#/me");
    const kept = Object.keys((await third.stored())?.marks ?? {}).length;
    check("all 24 marks are saved", kept === 24, kept);
    check("and every tab holds all 24", (await s.run(`Object.keys(S.marks).length`)) === 24 && (await t.run(`Object.keys(S.marks).length`)) === 24);
    third.close(); t.close(); s.close();
  });

  await section("every screen warns when progress cannot be saved", async () => {
    const block = `Storage.prototype.setItem=function(){throw new DOMException('blocked','SecurityError')};`;
    const s = await open({ before: block });
    await s.go("#/", NOCAM("{}", ""));
    check("Home warns from the first visit", !!(await s.run(`document.querySelector('.save-off')`)));
    await s.typeInto("#name", "Bo"); await s.click("#go");
    check("the lesson warns", !!(await s.run(`document.querySelector('.save-off')`)), await s.h1());
    await s.run(`ACTIONS.self()`); await s.click('nav a[href="#/"]');
    check("Home warns while counting the mark", !!(await s.run(`document.querySelector('.save-off')`)) && /Welcome back/.test(await s.h1()), await s.h1());
    s.close();
    // Saving that stops part way, as a full disk does.
    const f = await open();
    await f.go("#/sign/0/0", NOCAM("{}", "Sam"));
    check("no warning while saving works", !(await f.run(`document.querySelector('.save-off')`)));
    await f.run(`Storage.prototype.setItem=function(){throw new DOMException('full','QuotaExceededError')}`);
    await f.run(`ACTIONS.self()`); await sleep(100);
    check("the warning appears as soon as a save fails", !!(await f.run(`document.querySelector('.save-off')`)));
    f.close();
  });
}

// ---------------------------------------------------------------- the real camera
{
  const trackOn = `(()=>{const v=document.querySelector('.live-video');return !!v?.srcObject?.getVideoTracks?.().some((t)=>t.readyState==='live'&&t.enabled)})()`;
  const saysOff = `/Camera off/.test(document.querySelector('.you')?.textContent??'')`;

  await section("the screen and the camera always agree, with two tabs", async () => {
    const s = await open({ args: FAKE_CAMERA, real: true });
    await s.go("#/sign/0/0", RET.replace("camStarted=true", "camStarted=false"));
    await s.run(`ACTIONS.camgo()`);
    check("tab 1's camera is ready", await s.until(`live.state==='ready'`));
    const t = await s.second("#/sign/0/1");
    await t.run(`ACTIONS.nocam()`); await sleep(800);
    const agree = async (label) => {
      const on = await s.run(trackOn); const off = await s.run(saysOff);
      check(label, on !== off, { trackLive: on, saysCameraOff: off });
    };
    await agree("after tab 2 opts out, tab 1 says what its camera is doing");
    await s.click('nav a[href="#/"]'); await sleep(500);
    await s.navExpr(`'#/sign/0/2'`); await sleep(1500);
    await agree("and after leaving and reopening a lesson");
    await s.click(".cam-off, .cam-chip"); await sleep(800);
    check("turning tab 1's camera off stops its track", !(await s.run(trackOn)) && (await s.run(saysOff)));
    await s.navExpr(`'#/sign/0/0'`); await sleep(1500);
    check("and reopening a lesson does not start it behind 'Camera off'", !(await s.run(trackOn)) && (await s.run(saysOff)));
    // Turning the camera on from setup undoes an earlier "without the camera".
    await s.go("#/sign/0/0", FIRST + "S.nocam=true;");
    await s.run(`ACTIONS['camon-setup']()`); await sleep(300);
    await s.until(`live.state==='ready'`);
    await s.run(`ACTIONS.seen();ACTIONS['setup-done']()`); await sleep(1200);
    check("a camera turned on in setup is on in the lesson", (await s.run(trackOn)) && !(await s.run(saysOff)), await s.text(".you"));
    t.close(); s.close();
  });

  // Holds back one download: cut short with a 200, or failed outright.
  async function interfere(s, pattern, how) {
    let done = false;
    s.seen = 0;
    await s.send("Fetch.enable", { patterns: [{ urlPattern: pattern, requestStage: "Response" }] });
    s.on("Fetch.requestPaused", async (p) => {
      s.seen++;
      if (done || !p.responseStatusCode) return s.send("Fetch.continueRequest", { requestId: p.requestId });
      done = true;
      if (how === "fail") return s.send("Fetch.failRequest", { requestId: p.requestId, errorReason: "Failed" });
      const body = await s.send("Fetch.getResponseBody", { requestId: p.requestId });
      const bytes = Buffer.from(body.result.body, body.result.base64Encoded ? "base64" : "utf8");
      const cut = bytes.subarray(0, Math.floor(bytes.length * 0.06));
      await s.send("Fetch.fulfillRequest", { requestId: p.requestId, responseCode: 200, responseHeaders: [{ name: "content-type", value: "application/wasm" }], body: cut.toString("base64") });
    });
  }

  await section("Try again recovers after a cut-off download", async () => {
    for (const [name, pattern] of [["letter reader", "*ort-wasm*.wasm*"], ["hand tracker", "*vision_wasm_internal*.wasm*"]]) {
      const s = await open({ args: FAKE_CAMERA, real: true });
      await interfere(s, pattern, "cut");
      await s.go("#/sign/0/0", RET.replace("camStarted=true", "camStarted=false"));
      await s.run(`ACTIONS.camgo()`);
      await s.until(`live.state==='failed'||live.state==='ready'`, 30000);
      const state = await s.run(`live.state+' | '+live.message`);
      check(`${name}: the cut-off file was served`, s.seen >= 1, s.seen);
      // Either the first start fetches the file again by itself, or it fails and Try again recovers. It never stays broken.
      if (!state.startsWith("ready")) await s.run(`ACTIONS.camretry()`);
      check(`${name}: the camera reaches ready (first start: ${state})`, await s.until(`live.state==='ready'`, 30000), await s.run(`live.state+' | '+live.message`));
      check(`${name}: the file was fetched again, not reused`, s.seen >= 2, s.seen);
      await s.run(`ACTIONS.camretry()`);
      check(`${name}: and again`, await s.until(`live.state==='ready'`, 30000));
      s.close();
    }
    // Every file the reader needs, cut short once by a host whose cache headers let the browser keep the cut copy. Try
    // again, and even a reload, would read that kept copy, so the site must notice and go past the cache itself.
    network.cached = true;
    for (const [name, re] of [["letter reader", "ort-wasm.*\\.wasm$"], ["letter model", "letters\\.onnx$"], ["hand tracker", "vision_wasm_internal.*\\.wasm$"], ["hand model", "hand_landmarker\\.task$"], ["tracker loader", "vision_wasm_internal.*\\.js$"]]) {
      network.faults = [{ re, how: "cut", part: 0.5, times: 1 }];
      network.served = {};
      const s = await open({ args: FAKE_CAMERA, real: true });
      await s.go("#/sign/0/0", RET.replace("camStarted=true", "camStarted=false"));
      await s.run(`ACTIONS.camgo()`);
      await s.until(`live.state==='failed'||live.state==='ready'`, 40000);
      const first = await s.run(`live.state+' | '+live.message`);
      if (!first.startsWith("ready")) {
        check(`kept cut-off ${name}: the failure is in words`, !/object|Aborted|Trace|ERROR_CODE/.test(first), first);
        await s.run(`ACTIONS.camretry()`);
      }
      const used = Object.entries(network.served).filter(([path]) => new RegExp(re).test(path));
      check(`kept cut-off ${name}: the camera reaches ready (first start: ${first})`, await s.until(`live.state==='ready'`, 40000), [await s.run(`live.state+' | '+live.message`), used]);
      s.close();
    }
    network.cached = false;
    network.faults = [];
  });

  await section("a failed script download says so in words", async () => {
    const s = await open({ args: FAKE_CAMERA, real: true });
    await interfere(s, "*vision_wasm_internal*.js*", "fail");
    await s.go("#/sign/0/0", RET.replace("camStarted=true", "camStarted=false"));
    await s.run(`ACTIONS.camgo()`);
    await s.until(`live.state==='failed'`, 30000);
    const detail = await s.text(".cam-state .detail");
    check("the detail is not [object Event]", !!detail && !/object/i.test(detail), detail);
    await s.run(`ACTIONS.camretry()`);
    check("Try again then starts", await s.until(`live.state==='ready'`, 30000), await s.run(`live.state+' | '+live.message`));
    s.close();
  });
}

// Found by the review after the fixes: each one also checked against the earlier fixes' build.
{
  const s = await open();
  const focusIs = (sel) => s.run(`document.activeElement===document.querySelector(${JSON.stringify(sel)})`);
  const focusInSight = () => s.run(`(()=>{const r=document.activeElement.getBoundingClientRect();return r.top>=-1&&r.bottom<=innerHeight+1})()`);
  const quizThrough = async (n) => { for (let k = 0; k < n; k++) { await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next()`); await sleep(60); } };

  await section("focus, words and addresses after the review", async () => {
    // Next letter onto J: the heading has focus, and a second Enter does not mark J unseen.
    await s.go("#/test/name", NOCAM("{}", "Ojo"));
    await s.run(`ACTIONS.peek()`); await sleep(80); await s.run(`ACTIONS.self()`); await sleep(80);
    await s.run(`document.querySelector('[data-do=next]').focus()`);
    await s.key("Enter"); await sleep(250);
    check("after Next letter, J's heading has focus, not I drew it", /Sign the letter\s*J/.test(await s.h1()) && (await focusIs("main h1")), [await s.h1(), await s.run(`document.activeElement.outerHTML.slice(0,60)`)]);
    await s.key("Enter"); await sleep(250);
    check("so a second Enter does not mark J", (await s.run(`Q.how[1]`)) == null, await s.run(`JSON.stringify(Q.how)`));
    // Start onto a first letter drawn in the air does the same.
    await s.go("#/test/name", NOCAM("{}", "Jo"), { intro: true });
    await s.run(`document.querySelector('[data-do=begin]').focus()`);
    await s.key("Enter"); await sleep(250);
    check("after Start, J's heading has focus", await focusIs("main h1"), await s.run(`document.activeElement.outerHTML.slice(0,60)`));

    // In a short window, whatever gets focus is in sight.
    await s.view(640, 400, 1, false);
    await s.go("#/test/0", NOCAM("{}", "Sam"));
    await s.run(`ACTIONS.peek()`); await sleep(120);
    await s.run(`document.querySelector('[data-do=self]').focus()`);
    await s.key("Enter"); await sleep(250);
    check("640x400: Mine matches leaves focus on something in sight", await focusInSight(), await s.run(`document.activeElement.outerHTML.slice(0,60)`));
    await s.go("#/test/0", CAMON("{}", "Sam"));
    await s.run(`document.querySelector('main h1').focus()`);
    await s.run(`ACTIONS.sign()`); await sleep(2500);
    check("640x400: a camera pass moves focus to Next letter, in sight", (await focusIs('[data-do=next]')) && (await focusInSight()), await s.run(`document.activeElement.outerHTML.slice(0,60)`));
    await s.go("#/test/0", CAMON("{}", "Sam"));
    await s.run(`ACTIONS.misread()`); await sleep(150);
    await s.run(`scrollTo(0,9999)`);
    await s.run(`document.querySelector('[data-do=again]').focus()`);
    await s.key("Enter"); await sleep(250);
    check("640x400: Try again leaves focus in sight", await focusInSight(), await s.run(`document.activeElement.outerHTML.slice(0,60)`));
    // A redraw that keeps focus where it was, as the camera makes whenever a hand comes and goes, leaves the page where
    // the learner scrolled it.
    for (const sel of ["[data-k=next]", "main h1"]) {
      await s.go("#/sign/0/0", CAMON("{}", "Sam"));
      await s.run(`(()=>{const el=document.querySelector(${JSON.stringify(sel)});if(!el.matches("a,button"))el.tabIndex=-1;el.focus();return 1})()`);
      await s.run(`scrollTo(0, ${sel === "main h1" ? 9999 : 0})`); await sleep(100);
      const y = await s.run(`scrollY`);
      await s.run(`paint()`); await sleep(150);
      check(`640x400: with focus on ${sel}, a redraw does not scroll the page`, (await s.run(`scrollY`)) === y && (await focusIs(sel)), [y, await s.run(`scrollY`)]);
    }
    await s.view(1280, 800, 1, false);

    // The camera passed the letter, then was turned off: the box says so, and asks for nothing.
    await s.go("#/sign/0/0", CAMON("{}", "Sam"));
    await s.run(`ACTIONS.sign()`); await sleep(1500);
    await s.run(`ACTIONS.nocam()`); await sleep(200);
    check("lesson: the camera-off box says the camera read B", /camera already read B/.test(await s.text(".cam-state.off")), await s.text(".cam-state.off"));
    await s.go("#/test/0", CAMON("{}", "Sam"));
    const asked = await s.run(`T.letter`);
    await s.run(`ACTIONS.sign()`); await sleep(2500);
    await s.run(`ACTIONS.nocam()`); await sleep(200);
    const box = await s.text(".cam-state.off");
    check("quiz: the camera-off box says the camera read the letter", box.includes(`camera already read ${asked.toUpperCase()}`) && !/from memory/.test(box), box);

    // Once more starts a clean quiz and a clean result.
    await s.go("#/test/0", NOCAM("{}", "Sam", "S.reminderOffered=false;"));
    await quizThrough(3);
    await s.typeInto("#friend-done", "Amal"); await s.run(`document.querySelector('#friend-done').form.requestSubmit()`); await sleep(250);
    check("the first result said something about the link", (await s.text("form[data-form=share] .status")) !== "");
    await s.run(`document.querySelector('details.remind').open=true`);
    await s.run(`ACTIONS.restart()`); await sleep(150);
    await s.begin(); await quizThrough(3);
    check("after Once more, the result's friend field is empty", (await s.run(`document.querySelector('#friend-done').value`)) === "");
    check("with nothing said under it", (await s.text("#friend-done ~ .status, form[data-form=share] .status")) === "");
    check("and the reminder closed", !(await s.run(`document.querySelector('details.remind')?.open`)));
    // Once more on a warm-up asks the same letters again.
    await s.go("#/", NOCAM(`{${STILL.map((l) => `${l}:'self'`).join(",")}}`, "Sam", "S.seen={};"));
    await s.nav("#/warm/review");
    const first = await s.run(`Q.order.join('')`);
    await quizThrough(first.length);
    await s.run(`ACTIONS.restart()`); await sleep(150);
    check("Once more on a warm-up asks the same letters", (await s.run(`Q.order.join('')`)) === first, [first, await s.run(`Q.order.join('')`)]);

    // A word from You can spell is not called the learner's name.
    await s.go("#/", NOCAM("{}", "Sam"));
    await s.nav("#/spell/cat"); await s.nav("#/test/name-cat");
    check("CAT's quiz says Spell CAT, not your name", /Spell CAT from memory/.test(await s.text(".setup .lead")), await s.text(".setup .lead"));
    await s.go("#/", NOCAM("{}", "Sam")); await s.nav("#/test/name-sam");
    check("the learner's own name is still your name", /Spell your name/.test(await s.text(".setup .lead")));

    // A stray % in the address keeps the accented letters.
    await s.go("#/", NOCAM("{}", "Sam"));
    await s.navExpr(`'#/spell/Zo%C3%AB%'`); await sleep(200);
    check("Zoë with a stray % starts ZOE", (await s.strip()) === "ZOE", [await s.strip(), await s.run(`location.hash`)]);
    await s.navExpr(`'#/hi/Jos%C3%A9%'`);
    check("and a link for José% reads JOSE", /JOSE/.test(await s.text(".giant-name")), await s.text(".giant-name"));

    // The double tip only mentions the camera when the camera is checking.
    await s.go("#/sign/name-anna/1", NOCAM("{}", "Anna"));
    const tip = await s.text(".ref");
    check("with the camera off, the double tip says nothing about the camera", /Double letters/.test(tip) && !/camera counts/.test(tip), tip.slice(0, 200));
    await s.go("#/sign/name-anna/1", CAMON("{}", "Anna"));
    check("with it on, it still does", /camera counts it once/.test(await s.text(".ref")));

    // Skipping every letter is not a good run.
    await s.go("#/test/0", NOCAM("{}", "Sam"));
    for (let k = 0; k < 3; k++) { await s.run(`ACTIONS.skip()`); await sleep(60); }
    check("all skipped: no Good run", !/Good run/.test(await s.h1()) && /can wait/.test(await s.h1()), await s.h1());
    await s.go("#/test/0", NOCAM("{}", "Sam"));
    await s.run(`ACTIONS.skip()`); await sleep(60); await quizThrough(2);
    check("one skipped: still a good run", /Good run/.test(await s.h1()), await s.h1());

    // Addresses typed by hand that name nothing are put right, and so is the title. B and L are met, so there is a warm-up.
    await s.go("#/", NOCAM("{b:'self',l:'self'}", "Sam"));
    for (const [typed, right] of [["#/sign/NAME-mia/0", "#/course"], ["#/test/warm", "#/course"], ["#/compare/xyz/0", "#/course"], ["#/sign/00/0", "#/course"], ["#/sign/0/7", "#/sign/0/2"], ["#/sign/name-mia/1x", "#/sign/name-mia/1"], ["#/compare/mnt/9", "#/compare/mnt/2"], ["#/warm/xyz", "#/warm/review"]]) {
      await s.nav(typed); await sleep(150);
      check(`${typed} goes to ${right}`, (await s.run(`location.hash`)) === right, await s.run(`location.hash`));
    }
    await s.nav("#/sign/0/7"); await sleep(150);
    check("and the title names the letter shown", /^Letter W/.test(await s.run(`document.title`)), await s.run(`document.title`));

    // A redraw while the day is half typed keeps a whole date in the field, and keeps focus in it.
    await resultWithReminder(s);
    await s.run(`document.querySelector('details.remind').open=true`);
    const day = await s.run(`document.querySelector('#remind-day').value`);
    await s.run(`document.querySelector('#remind-day').focus()`);
    await s.send("Input.dispatchKeyEvent", { type: "rawKeyDown", key: "Backspace", code: "Backspace", windowsVirtualKeyCode: 8 });
    await s.send("Input.dispatchKeyEvent", { type: "keyUp", key: "Backspace", code: "Backspace", windowsVirtualKeyCode: 8 });
    const half = await s.run(`(()=>{const d=document.querySelector('#remind-day');return d.value+'|'+d.validity.badInput})()`);
    await s.run(`paint()`); await sleep(150);
    check("a half-typed day is whole again after a redraw", (await s.run(`document.querySelector('#remind-day').value`)) === day, [day, half, await s.run(`document.querySelector('#remind-day').value`)]);
    check("and focus stays in the day field", await focusIs("#remind-day"), await s.run(`document.activeElement.outerHTML.slice(0,60)`));

    // The suggested time is always one that exists, even when the clocks go forward over it tomorrow.
    await s.run(CATCH_FILES);
    for (const [zone, y, mo, d, hh, mm, day2, time2] of [["America/New_York", 2027, 3, 13, 2, 30, "2027-03-14", "03:30"], ["Europe/London", 2027, 3, 27, 1, 20, "2027-03-28", "02:20"], ["Australia/Lord_Howe", 2027, 10, 2, 2, 10, "2027-10-03", "02:40"]]) {
      await s.send("Emulation.setTimezoneOverride", { timezoneId: zone });
      await s.load(); await s.run(CLOCK); await s.run(CATCH_FILES);
      await setClock(s, y, mo, d, hh, mm);
      await resultWithReminder(s);
      const suggested = await s.run(`(()=>{const f=document.querySelector('form[data-form=remind]');return f.elements.day.value+' '+f.elements.time.value})()`);
      await s.submit("form[data-form=remind]");
      check(`${zone}: the suggestion ${suggested} downloads as it is`, suggested === `${day2} ${time2}` && /^Downloaded/.test(await s.text("form[data-form=remind] .status")), [suggested, await s.text("form[data-form=remind] .status")]);
      // Pressed twice, it is the same calendar event.
      await s.run(`document.querySelector('details.remind')&&document.querySelector('form[data-form=remind]').requestSubmit()`); await sleep(250);
      const uids = await s.run(`Promise.all(window.__files.map((b)=>b.text())).then((t)=>t.map((x)=>x.match(/UID:\\S+/)?.[0]))`);
      check(`${zone}: Download twice gives one event`, uids.length === 2 && uids[0] === uids[1], uids);
    }
    await s.send("Emulation.setTimezoneOverride", { timezoneId: "" });
    await s.load();
    check("no script errors", !s.errors.length, s.errors);
  });
  s.close();
}

{
  const s = await open();
  await section("Z flips for a left hand, and double J and Z are drawn twice", async () => {
    const flip = (sel) => s.run(`getComputedStyle(document.querySelector('${sel}')).transform`);
    for (const l of ["j", "z"]) {
      for (const left of [false, true]) {
        await s.go("#/letter/" + l, RET + `;S.left=${left};theme()`);
        check(`${l} drawing ${left ? "flips for a left hand" : "stays as drawn for a right hand"}`, (await flip(".ref .hand")) === (left ? "matrix(-1, 0, 0, 1, 0, 0)" : "none"), await flip(".ref .hand"));
      }
    }
    await s.go("#/sign/name-buzz/2", RET + ";S.left=false;theme()");
    check("a double Z lesson says to draw it twice", (await s.text(".say")).includes("Double Z: draw it twice.") && !/bounce|slide/.test(await s.text("main")), await s.text(".say"));
    await s.go("#/sign/name-anna/1");
    check("a double still letter keeps the bounce or slide", (await s.text(".say")).includes("small bounce or a slide"), await s.text(".say"));
    await s.go("#/test/name-hajj");
    await s.run(`(()=>{Q.i=2;paint();return 1})()`); await sleep(150);
    check("a double J in the quiz says to draw it twice", (await s.text(".moving")).includes("Double J: draw it twice."), await s.text("main"));
  });
  s.close();
}

await finish();
