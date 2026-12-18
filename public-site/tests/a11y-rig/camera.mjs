// The real camera, end to end, with Chrome's fake camera (a moving test picture with no hand in it).
// Needs `npm run build:test` first. Readings that stand for a hand are fed in directly, because no real hand is available.
import { launch, sleep } from "./lib.mjs";

const FAKE = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"];
let failures = 0;
const check = (name, ok, extra = "") => { if (!ok) failures++; console.log(`${ok ? "pass" : "FAIL"}  ${name}${extra ? "  " + extra : ""}`); };

// Counts the camera streams the page opens and how many are still running.
const TRACK = `(() => { const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices); window.__streams = []; window.__asks = 0;
  navigator.mediaDevices.getUserMedia = async (c) => { window.__asks++; const s = await real(c); window.__streams.push(s); return s; }; })();`;
const RETURNING = `S.marks={b:'learned',l:'learned',w:'learned',a:'once',i:'once'};S.name='Sam';S.setup=true;S.nocam=false;S.days={};save();camStarted=false;`;

// A crash must not leave browsers running behind it.
const sessions = [];
const closeAll = () => { for (const x of sessions) { try { x.close(); } catch {} } };
process.on("uncaughtException", (e) => { console.log("crashed:", e.message); closeAll(); process.exit(1); });
process.on("unhandledRejection", (e) => { console.log("crashed:", e?.message ?? e); closeAll(); process.exit(1); });

async function open(args, w = 1280, h = 690) {
  const s = await launch({ args });
  sessions.push(s);
  await s.view(w, h);
  await s.send("Page.addScriptToEvaluateOnNewDocument", { source: TRACK });
  await s.send("Page.navigate", { url: s.url + "?camera=real" });
  await sleep(1200);
  s.until = async (expr, ms = 25000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await s.run(`!!(${expr})`)) return true; await sleep(150); } return false; };
  s.click = async (sel) => {
    const t = Date.now();
    while (Date.now() - t < 4000) {
      if (await s.run(`(()=>{const el=document.querySelector(${JSON.stringify(sel)});if(!el)return false;el.click();return true})()`)) return true;
      await sleep(100);
    }
    console.log(`note: nothing to click for ${sel}`);
    return false;
  };
  s.live = () => s.run(`({state:live.state,hand:live.hand,nohand:live.nohand,cam:CAM})`);
  s.streams = () => s.run(`({opened:window.__streams.length,running:window.__streams.reduce((n,x)=>n+x.getTracks().filter(t=>t.readyState==='live').length,0),src:!!document.querySelector('.live-video')?.srcObject})`);
  // A learner presses Start on the quiz's opening screen.
  s.start = async () => { await s.run(`(()=>{if(location.hash.startsWith('#/test/')&&window.Q&&Q.i===0&&!Q.begun)ACTIONS.begin();return 1})()`); await sleep(150); };
  s.go = async (hash, pre = RETURNING) => { await s.run(`(()=>{${pre};location.hash=${JSON.stringify(hash)};paint();return 1})()`); await sleep(300); await s.start(); };
  return s;
}
const fresh = async (s) => { await s.go("#/"); await s.go("#/sign/0/0"); };

/* ---- 1. start from a click, picture, nohand, pretend buttons, header chip ---- */
{
  const s = await open(FAKE);
  await fresh(s);
  const cameraFiles = () => s.run(`performance.getEntriesByType('resource').map(r => r.name).filter(url => /reader-|[.]wasm|[.]task|[.]onnx|vision_wasm/.test(url))`);
  check("no camera downloads before activation", (await cameraFiles()).length === 0);
  await s.run(`ACTIONS.camgo(); ACTIONS.nocam(); true`);
  await sleep(500);
  check("cancelling while the reader loads never asks for a camera", await s.run(`__asks === 0 && live.state === 'off'`));
  await fresh(s);
  check("asks first (no camera before a click)", (await s.streams()).opened === 0 && await s.run(`!!document.querySelector('[data-do=camgo]')`));
  await s.click("[data-do=camgo]");
  check("shows the loading box at once", await s.until(`CAM==='loading' && document.querySelector('.cam-state h2')?.textContent.includes('hand reader')`, 4000));
  check("loading box has a way to turn the camera off", await s.run(`!!document.querySelector('.cam-state [data-do=nocam]')`));
  check("camera reaches ready", await s.until(`live.state==='ready'`));
  check("no hand followed yet: the picture asks to show your hand", await s.until(`document.querySelector('.mirror figcaption')?.textContent==='Show your hand' && live.searching`, 2500));
  check("Reset hand is a real button with a name, at least 24 px", await s.run(`(()=>{const b=document.querySelector('.mirror .cam-reset');if(!b||b.tagName!=='BUTTON')return false;const r=b.getBoundingClientRect();return r.width>=24&&r.height>=24&&b.textContent==='Reset hand'&&!b.disabled})()`));
  check("Reset hand sits left of Turn the camera off, not on top of it", await s.run(`(()=>{const a=document.querySelector('.mirror .cam-reset').getBoundingClientRect(),b=document.querySelector('.mirror .cam-off').getBoundingClientRect();return a.right<=b.left})()`));
  await s.run(`document.querySelector('.mirror .cam-reset').focus()`);
  await s.click(".mirror .cam-reset");
  await sleep(300);
  check("pressing Reset hand keeps focus on it and the camera running", await s.run(`document.activeElement?.dataset.do==='resethand' && live.state==='ready'`) && (await s.streams()).running === 1);
  await sleep(500);
  check("picture is in the camera area", await s.run(`!!document.querySelector('.live-slot canvas') && document.querySelector('.live-slot canvas').width>0`));
  check("video is playing", await s.run(`(()=>{const v=document.querySelector('.live-video');return v.videoWidth>0&&!v.paused})()`));
  check("pretend buttons stay beside the real camera", await s.run(`!!document.querySelector('[data-do=sign]') && !!document.querySelector('[data-do=misread]')`));
  check("turn-off button in the camera area", await s.run(`!!document.querySelector('.mirror .cam-off')`));
  check("header says the camera is on", await s.run(`document.querySelector('.cam-chip')?.textContent.includes('Turn it off')`));
  check("announced in the status region", await s.run(`document.getElementById('cam-status').textContent==='Camera on.'`));
  check("no hand in the fake picture becomes 'no hand seen' after a moment", await s.until(`live.nohand && document.querySelector('.nohand')`, 8000));
  await sleep(200);
  check("and is announced", await s.run(`document.getElementById('cam-status').textContent.includes("can't see your hand")`));
  const fit = await s.run(`(()=>{const m=document.getElementById('main').getBoundingClientRect();return {bottom:Math.round(m.bottom),vh:innerHeight}})()`);
  check("lesson with live camera fits 1280x690", fit.bottom <= fit.vh, JSON.stringify(fit));
  const sizes = await s.run(`['.cam-off','.cam-chip'].map(q=>{const r=document.querySelector(q).getBoundingClientRect();return [q,Math.round(r.width),Math.round(r.height)]})`);
  check("small buttons are at least 24 px", sizes.every(([, w, h]) => w >= 24 && h >= 24), JSON.stringify(sizes));
  // pretend still works with the real camera on
  await s.click("[data-do=sign]");
  check("pretend 'I signed it' still works", await s.until(`T.state==='passed'`, 4000));
  check("page has no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 2. off and on again, many times, then rapid toggling: the bug that once broke the friends site ---- */
{
  const s = await open(FAKE);
  await fresh(s);
  await s.click("[data-do=camgo]");
  check("cycle 0: on", await s.until(`live.state==='ready'`));
  for (let i = 1; i <= 6; i++) {
    await s.click(".mirror .cam-off");
    const off = await s.until(`live.state==='off' && document.querySelector('.cam-state h2')?.textContent==='Camera off'`, 4000);
    const st = await s.streams();
    check(`cycle ${i}: off shows the camera-off box and lets go of the camera`, off && st.running === 0 && !st.src, JSON.stringify(st));
    await s.click("[data-do=camon]");
    const on = await s.until(`live.state==='ready' && document.querySelector('.live-slot canvas')`);
    const st2 = await s.streams();
    check(`cycle ${i}: on again is ready, one camera running, picture back`, on && st2.running === 1 && await s.run(`document.querySelector('.live-video').videoWidth>0 && document.querySelector('h1')?.textContent.includes('Letter')`), JSON.stringify(st2));
  }
  // rapid: toggle without waiting
  for (const sel of [".mirror .cam-off", "[data-do=camon]", ".cam-chip, .mirror .cam-off, .cam-state [data-do=nocam]", "[data-do=camon]", ".mirror .cam-off, .cam-chip, .cam-state [data-do=nocam]", "[data-do=camon]"]) { await s.click(sel); await sleep(30); }
  check("rapid toggling ends ready", await s.until(`live.state==='ready'`));
  await sleep(1500);
  const st = await s.streams();
  check("rapid toggling leaves exactly one camera running", st.running === 1, JSON.stringify(st));
  check("the page is still whole after all of it", await s.run(`document.querySelector('#app main h1') && document.querySelector('.live-slot canvas') && document.querySelector('nav')`));
  // turn off from the header chip
  await s.click(".cam-chip");
  check("header chip turns it off", await s.until(`live.state==='off'`, 4000) && (await s.streams()).running === 0);
  check("cycles: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 3. the camera is only open on screens that use it, and the light goes out between them ---- */
{
  const s = await open(FAKE);
  await fresh(s);
  await s.click("[data-do=camgo]");
  await s.until(`live.state==='ready'`);
  check("on a lesson screen one camera is running", (await s.streams()).running === 1);
  await s.go("#/course", "");
  await sleep(300);
  let st = await s.streams();
  check("leaving a camera screen lets go of the camera (light off)", st.running === 0 && !st.src, JSON.stringify(st));
  check("the state is idle, not off", (await s.live()).state === "idle");
  check("the page does not say the camera is in use", await s.run(`document.querySelector('.cam-chip')?.textContent.includes('only when you sign')`));
  check("picture is not in a screen without a camera area", await s.run(`!document.querySelector('.live-slot')`));
  await s.go("#/sign/0/1", "");
  check("a lesson screen starts the camera again by itself", await s.until(`live.state==='ready' && document.querySelector('.live-slot canvas')`, 25000));
  st = await s.streams();
  check("and exactly one camera is running", st.running === 1, JSON.stringify(st));
  await s.go("#/sign/0/2", "");
  await sleep(400);
  st = await s.streams();
  check("moving between letters keeps the same camera (no restart)", st.running === 1 && st.opened === 2, JSON.stringify(st));
  check("picture follows to the next letter", await s.until(`document.querySelector('.live-slot canvas')`, 3000));
  await sleep(800);
  const moving = await s.run(`(()=>{const c=document.querySelector('.live-slot canvas');const g=c.getContext('2d');const a=g.getImageData(0,0,c.width,c.height).data;return new Promise(r=>setTimeout(()=>{const b=g.getImageData(0,0,c.width,c.height).data;let d=0;for(let i=0;i<a.length;i+=97)if(a[i]!==b[i])d++;r(d)},400))})()`);
  check("the picture is live (it changes from frame to frame)", moving > 0, `${moving} samples differ`);
  // the quiz opening screen shows no camera, so the light is off until Start
  await s.go("#/", "");
  await s.run(`(()=>{${RETURNING};location.hash='#/test/0';paint();return 1})()`);
  await sleep(500);
  st = await s.streams();
  check("the quiz Start screen has the camera off", st.running === 0 && !!(await s.run(`document.querySelector('[data-do=begin]')`)), JSON.stringify(st));
  await s.start();
  check("pressing Start turns the camera on", await s.until(`live.state==='ready' && document.querySelector('.live-slot canvas')`, 25000) && (await s.streams()).running === 1);
  await s.go("#/me", "");
  await sleep(300);
  check("leaving the quiz turns it off again", (await s.streams()).running === 0);
  // many quick moves end in the right place with at most one camera
  for (const h of ["#/sign/0/0", "#/", "#/sign/0/1", "#/course", "#/sign/0/2", "#/me", "#/sign/0/3"]) await s.run(`location.hash=${JSON.stringify(h)}`);
  check("quick navigation ends with the camera ready on the lesson", await s.until(`live.state==='ready' && document.querySelector('.live-slot canvas')`, 25000));
  await sleep(1000);
  st = await s.streams();
  check("quick navigation leaves exactly one camera running", st.running === 1, JSON.stringify(st));
  // quick moves away end with none running
  for (const h of ["#/sign/0/0", "#/", "#/sign/0/1", "#/course"]) await s.run(`location.hash=${JSON.stringify(h)}`);
  await sleep(1500);
  st = await s.streams();
  check("quick navigation away leaves no camera running", st.running === 0, JSON.stringify(st));
  // turning it off for good stays off
  await s.go("#/sign/0/1", "");
  await s.until(`live.state==='ready'`, 25000);
  await s.click(".cam-chip");
  await sleep(300);
  await s.go("#/sign/0/2", "");
  await sleep(1500);
  check("turned off on purpose, it does not come back", (await s.live()).state === "off" && (await s.streams()).running === 0);
  check("screens: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 3b. phone with the live camera ---- */
{
  const s = await open(FAKE, 390, 844);
  await s.run(`(()=>{${RETURNING};location.hash='#/test/0';paint();return 1})()`);
  await sleep(300);
  await s.start();
  await sleep(300);
  await s.click("[data-do=camgo]");
  await s.until(`live.state==='ready' && document.querySelector('.live-slot canvas')`);
  await sleep(500);
  const m = await s.run(`({sw:document.documentElement.scrollWidth,cw:document.documentElement.clientWidth,btn:[...document.querySelectorAll('.cam-off,.cam-chip,.sim button')].map(b=>{const r=b.getBoundingClientRect();return [Math.round(r.width),Math.round(r.height)]})})`);
  check("phone: the live picture is showing", await s.run(`!!document.querySelector('.quiz .live-slot canvas')`));
  check("phone: no sideways scroll with the live camera", m.sw <= m.cw, JSON.stringify(m));
  check("phone: every camera button is at least 24 px", m.btn.every(([w, h]) => w >= 24 && h >= 24), JSON.stringify(m.btn));
  check("phone: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 4. a held letter passes, a steady wrong letter in a quiz is a miss ---- */
{
  const s = await open(FAKE);
  await fresh(s);
  await s.click("[data-do=camgo]");
  const ready = await s.until(`live.state==='ready'`);
  check("study: camera ready before simulated readings", ready, await s.run(`[live.state, live.message, T.letter]`));
  check("study: the target is B", await s.run(`T.letter==='b'`));
  // The fake camera keeps sending its own "no hand" readings, so each scripted run happens inside one uninterrupted step.
  const run = (steps) => s.run(`(()=>{const out=[];const f=(l,a,b)=>{for(let t=a;t<=b;t+=100)onReading(l?{letter:l,probability:1}:null,t)};${steps};return out})()`);
  const r = await run(`f('k',0,300);out.push([T.state,T.read]);f('b',400,700);out.push(T.state);f('k',800,800);f('b',900,1300);out.push(T.state);f('b',1400,1500);out.push(T.state)`);
  check("study: the reading shows as it changes", JSON.stringify(r[0]) === JSON.stringify(["idle", "k"]), JSON.stringify(r[0]));
  check("study: the right letter starts the hold", r[1] === "holding", r[1]);
  check("study: one stray reading is forgiven", r[2] === "holding", r[2]);
  check("study: held for a second passes", r[3] === "passed", r[3]);
  await sleep(200);
  check("study: passing says so", await s.run(`document.getElementById('say').textContent.includes('The tool read B')`));

  await s.go("#/test/0", RETURNING + `camStarted=true;`);
  await s.until(`document.querySelector('.quiz') && document.querySelector('.live-slot')`, 5000);
  check("quiz shows the live camera", await s.run(`!!document.querySelector('.quiz .live-slot canvas')`));
  const target = await s.run(`T.letter`);
  const other = target === "w" ? "l" : "w";
  const q1 = await run(`f('${other}',0,3800);out.push(T.state);f('${other}',3900,4000);out.push(T.state)`);
  check("quiz: a wrong letter held for under four seconds is not yet a miss", q1[0] === "idle", q1[0]);
  check("quiz: held for four seconds is a miss", q1[1] === "missed", q1[1]);
  check("quiz: a miss shows the try-again button", await s.run(`!!document.querySelector('[data-do=again]')`));
  await s.click("[data-do=again]");
  check("quiz: try again goes back to waiting", await s.until(`T.state==='idle'`, 2000));
  const q2 = await run(`f(T.letter,100000,102000);out.push(T.state)`);
  check("quiz: two seconds on the right letter passes", q2[0] === "passed", q2[0]);
  check("quiz: the pass is remembered", await s.run(`S.marks[T.letter]==='once'||S.marks[T.letter]==='learned'`));
  check("hold logic: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 5. permission refused ---- */
{
  const s = await open(["--use-fake-device-for-media-stream", "--deny-permission-prompts"]);
  await fresh(s);
  await s.click("[data-do=camgo]");
  check("refused: shows the blocked screen", await s.until(`live.state==='blocked' && document.querySelector('.cam-state h2')?.textContent==='The camera is blocked'`, 8000));
  check("refused: offers try again and carrying on", await s.run(`!!document.querySelector('[data-do=camretry]') && !!document.querySelector('[data-do=nocam]')`));
  check("refused: announced", await s.run(`document.getElementById('cam-status').textContent==='The camera is blocked.'`));
  check("refused: no camera left running", (await s.streams()).running === 0);
  await s.click("[data-do=camretry]");
  check("refused: try again tries again, and is still blocked", await s.until(`live.state==='blocked'`, 8000));
  const asked = await s.run(`window.__asks ?? 0`);
  await s.go("#/", "");
  await s.go("#/sign/0/1", "");
  await sleep(1200);
  check("refused: moving between screens does not ask the browser again", (await s.live()).state === "blocked" && (await s.run(`window.__asks ?? 0`)) === asked);
  check("refused: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 6. a camera that fails to start, then works ---- */
{
  const s = await open(FAKE);
  await fresh(s);
  await s.run(`window.__real = navigator.mediaDevices.getUserMedia; navigator.mediaDevices.getUserMedia = () => Promise.reject(new DOMException('in use','NotReadableError')); true`);
  await s.click("[data-do=camgo]");
  check("other failure: shows the did-not-start screen with details", await s.until(`live.state==='failed' && document.querySelector('.cam-state h2')?.textContent==='The camera did not start' && document.querySelector('.detail')?.textContent==='in use'`, 8000));
  await s.run(`navigator.mediaDevices.getUserMedia = window.__real; true`);
  await s.click("[data-do=camretry]");
  check("other failure: try again then works", await s.until(`live.state==='ready'`));
  check("other failure: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

/* ---- 7. first-run setup ---- */
{
  const s = await open(FAKE);
  await s.go("#/", `S.marks={};S.name='';S.setup=false;S.nocam=false;save();camStarted=false;`);
  await s.go("#/sign/0/0", `S.marks={};S.name='';S.setup=false;S.nocam=false;save();camStarted=false;`);
  check("setup: starts with the explanation", await s.run(`document.querySelector('h1')?.textContent==='Before you start'`));
  await s.click("[data-do=camon-setup]");
  check("setup: reaches 'hold up your hand' with the live picture", await s.until(`document.querySelector('h1')?.textContent==='Hold up your hand' && document.querySelector('.check .live-slot canvas')`));
  check("setup: no Start until a hand is seen", await s.run(`!document.querySelector('[data-do=setup-done]')`));
  await s.until(`live.state==='ready' && document.querySelector('[data-do=seen]')`, 20000);
  check("setup: the pretend 'hand is seen' button is there once the camera is ready", await s.run(`!!document.querySelector('[data-do=seen]')`));
  await s.click("[data-do=seen]");
  check("setup: pretending a hand unlocks Start", await s.until(`document.querySelector('[data-do=setup-done]')`, 3000));
  check("setup: no script errors", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

console.log(failures === 0 ? "\nall camera checks passed" : `\n${failures} camera check(s) FAILED`);
await sleep(1500);
process.exit(failures === 0 ? 0 : 1);
