import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { readFileSync, existsSync } from "node:fs";
import { extname } from "node:path";
import { fileURLToPath } from "node:url";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const DIST = process.env.RIG_DIST ? process.env.RIG_DIST.replace(/\/?$/, "/") : fileURLToPath(new URL("../../dist-test/", import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".wasm": "application/wasm", ".svg": "image/svg+xml", ".json": "application/json", ".woff2": "font/woff2", ".onnx": "application/octet-stream", ".task": "application/octet-stream" };

/* Faults a test can ask for: the next `times` requests whose path matches `re` are cut short ("cut", still status 200),
   refused ("fail", 503) or dropped ("drop"). With `cached` on, files are sent with the cache headers a typical static host
   uses, so the browser keeps whatever it was sent, cut short or not. `served` counts requests by path. */
export const network = { faults: [], cached: false, served: {} };

/* The page needs a server, not a file: the camera, the model and the tracker are loaded by address. */
export function serve() {
  return new Promise((resolve) => {
    const server = createServer((req, res) => {
      const pathname = decodeURIComponent(new URL(req.url, "http://x").pathname);
      network.served[pathname] = (network.served[pathname] ?? 0) + 1;
      const path = DIST + pathname.replace(/^\//, "");
      const file = existsSync(path) && !path.endsWith("/") ? path : DIST + "index.html";
      const headers = { "content-type": TYPES[extname(file)] ?? "application/octet-stream" };
      if (network.cached && file !== DIST + "index.html") headers["cache-control"] = pathname.startsWith("/assets/") ? "public, max-age=31536000, immutable" : "public, max-age=3600";
      let body = readFileSync(file);
      const fault = network.faults.find((f) => f.times > 0 && new RegExp(f.re).test(pathname));
      if (fault) {
        fault.times--;
        if (fault.how === "fail") return res.writeHead(503).end("down");
        if (fault.how === "drop") return res.socket.destroy();
        body = body.subarray(0, Math.floor(body.length * (fault.part ?? 0.06)));
      }
      res.writeHead(200, headers);
      res.end(body);
    });
    server.listen(0, "127.0.0.1", () => resolve({ url: `http://127.0.0.1:${server.address().port}/`, close: () => server.close() }));
  });
}
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* The first-visit privacy popup covers the page, so it is kept from opening unless a script asks for it with
   \`privacy: true\`. Nothing is saved, so the visitor is still new. privacy.mjs checks the popup itself. */
const NO_PRIVACY_POPUP = `const showModal = HTMLDialogElement.prototype.showModal;
  HTMLDialogElement.prototype.showModal = function () { if (this.id !== "privacy-notice") showModal.call(this); };`;

export async function launch({ args = [], privacy = false } = {}) {
  const site = await serve();
  const profile = mkdtempSync(join(tmpdir(), "ft-dc-"));
  const chrome = spawn(process.env.CHROME_PATH ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--hide-scrollbars=false", ...args, "about:blank"], { stdio: "ignore" });
  // Chrome writes its chosen port in this profile, so a previous test cannot answer for it.
  let port;
  let target;
  for (let i = 0; i < 60; i++) {
    try {
      port = Number(readFileSync(join(profile, "DevToolsActivePort"), "utf8").split("\n")[0]);
      target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page");
      if (target) break;
    } catch {}
    await sleep(200);
  }
  if (!target) {
    chrome.kill();
    site.close();
    throw new Error("Chrome did not open a test tab");
  }
  const s = await connect(target.webSocketDebuggerUrl, site, privacy);
  // Another tab in the same browser and profile, so it shares the page's saved progress, as a learner's second tab does.
  s.tab = async () => {
    const t = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
    const other = await connect(t.webSocketDebuggerUrl, site, privacy);
    other.close = () => { try { other.ws.close(); } catch {} fetch(`http://127.0.0.1:${port}/json/close/${t.id}`).catch(() => {}); };
    return other;
  };
  // The profile folder holds Chrome's cache (tens of MB per run), so it is removed once Chrome has exited.
  s.close = () => {
    try { s.ws.close(); } catch {}
    chrome.once("exit", () => { try { rmSync(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 150 }); } catch {} });
    chrome.kill();
    site.close();
  };
  return s;
}

async function connect(wsUrl, site, privacy) {
  const ws = new WebSocket(wsUrl);
  await new Promise((r) => (ws.onopen = r));
  let id = 0; const waiting = new Map(); const errors = []; const listeners = new Map();
  ws.onmessage = (m) => {
    const d = JSON.parse(m.data);
    if (d.method && listeners.has(d.method)) for (const fn of listeners.get(d.method)) fn(d.params);
    if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); }
    if (d.method === "Runtime.consoleAPICalled" && d.params.type === "error" && !String(d.params.args[0]?.value ?? "").startsWith("INFO:")) errors.push("console.error: " + d.params.args.map((a) => a.description ?? a.value ?? "").join(" ").split("\n")[0]);
    if (d.method === "Runtime.exceptionThrown") errors.push((d.params.exceptionDetails.exception?.description ?? d.params.exceptionDetails.text).split("\n")[0]);
  };
  const send = (method, params = {}) => new Promise((res) => { const n = ++id; waiting.set(n, res); ws.send(JSON.stringify({ id: n, method, params })); });
  await send("Runtime.enable"); await send("Page.enable"); await send("Accessibility.enable");
  await send("Emulation.setFocusEmulationEnabled", { enabled: true });
  if (!privacy) await send("Page.addScriptToEvaluateOnNewDocument", { source: NO_PRIVACY_POPUP });
  const s = {
    send, errors, ws, url: site.url,
    // Calls fn for each protocol event of this name, such as "Network.requestWillBeSent".
    on(method, fn) { listeners.set(method, [...(listeners.get(method) ?? []), fn]); },
    async run(expr) {
      const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
      if (r.result?.exceptionDetails) throw new Error("page: " + (r.result.exceptionDetails.exception?.description ?? "").split("\n")[0]);
      return r.result?.result?.value;
    },
    // Phones and tablets also get touch, so the page sees a coarse pointer as it would on the real device.
    async view(w, h, dsf = 1, mobile = false) { await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: dsf, mobile }); await send("Emulation.setTouchEmulationEnabled", { enabled: mobile, maxTouchPoints: mobile ? 5 : 1 }); },
    async media({ scheme = "light", reduced = "no-preference", forced = "none" } = {}) {
      await send("Emulation.setEmulatedMedia", { media: "", features: [
        { name: "prefers-color-scheme", value: scheme }, { name: "prefers-reduced-motion", value: reduced }, { name: "forced-colors", value: forced }] });
    },
    async open() { await send("Page.navigate", { url: site.url }); await sleep(700); },
    async key(key, mods = 0) {
      const map = { Tab: [9, "Tab", ""], Enter: [13, "Enter", "\r"], " ": [32, "Space", " "], Escape: [27, "Escape", ""], ArrowDown: [40, "ArrowDown", ""] };
      const [code, name, text] = map[key];
      await send("Input.dispatchKeyEvent", { type: text ? "keyDown" : "rawKeyDown", key, code: name, windowsVirtualKeyCode: code, modifiers: mods, text });
      await send("Input.dispatchKeyEvent", { type: "keyUp", key, code: name, windowsVirtualKeyCode: code, modifiers: mods });
      await sleep(40);
    },
    async type(text) { await send("Input.insertText", { text }); await sleep(40); },
    async shot(path, clip) {
      const r = await send("Page.captureScreenshot", { format: "png", ...(clip ? { clip: { ...clip, scale: 1 } } : {}) });
      writeFileSync(path, Buffer.from(r.result.data, "base64"));
    },
  };
  return s;
}

/* Chrome's own pretend camera, for the scripts that run the real camera code. */
export const FAKE_CAMERA = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"];

/* For the regression scripts: counts failed checks, and closes every browser they opened, also when a script crashes. */
export function suite() {
  let failures = 0;
  const sessions = [];
  const closeAll = () => { for (const x of sessions) { try { x.close(); } catch {} } };
  process.on("uncaughtException", (e) => { console.log("crashed:", e.message); closeAll(); process.exit(1); });
  process.on("unhandledRejection", (e) => { console.log("crashed:", e?.message ?? e); closeAll(); process.exit(1); });
  return {
    sessions,
    fail() { failures++; },
    check(name, ok, extra = "") {
      if (!ok) failures++;
      console.log(`${ok ? "pass" : "FAIL"}  ${name}${extra !== "" ? "  " + (typeof extra === "string" ? extra : JSON.stringify(extra)) : ""}`);
    },
    async finish() {
      console.log(failures ? `\n${failures} check(s) FAILED` : "\nall checks passed");
      await sleep(1500);
      closeAll();
      process.exit(failures ? 1 : 0);
    },
  };
}

/* Page states, set directly in the page's own variables. A hash change resets the quiz a moment later, so setup waits for it. */
export const RET = `S.marks={b:'learned',l:'learned',w:'learned',a:'once',i:'once'};S.name='Sam';S.setup=true;S.nocam=false;S.days={};S.spacingSeen=false;S.reminderOffered=false;S.reminded=false;camStarted=true;CAM='ready';`;
export const FIRST = `S.marks={};S.name='';S.setup=false;S.nocam=false;S.days={};S.spacingSeen=false;S.reminderOffered=false;S.reminded=false;camStarted=false;CAM='ready';`;
const cHash = `'#/sign/'+lessonOf('c')+'/'+D.LESSONS[lessonOf('c')].indexOf('c')`;
const jHash = `'#/sign/'+lessonOf('j')+'/'+D.LESSONS[lessonOf('j')].indexOf('j')`;
const toC = `while(Q&&T.letter!=='c'&&Q.i<Q.order.length-1)onward(false);`;
/* Set up, working without the camera, which is how most quiz logic is reached. */
export const NOCAM = (marks, name, more = "") => `S.marks=${marks};S.name=${JSON.stringify(name)};S.setup=true;S.nocam=true;S.days={};S.spacingSeen=true;S.reminderOffered=true;S.reminded=false;camStarted=false;CAM='ready';${more}`;
export const SCENES = {
  "first-home":       { pre: FIRST, hash: "#/" },
  "first-home-typed": { pre: FIRST + `S.name='Anna';save();`, hash: "#/" },
  "setup-intro":      { pre: FIRST, hash: "#/sign/0/0" },
  "setup-hand":       { pre: FIRST, hash: "#/sign/0/0", post: `ACTIONS['camon-setup']();` },
  "lesson-b":         { pre: RET, hash: "#/sign/0/0" },
  "lesson-c-hard":    { pre: RET, hash: cHash },
  "lesson-j-moving":  { pre: RET, hash: jHash },
  "lesson-name-anna": { pre: RET + `S.name='Anna';save();`, hash: "#/sign/name/0" },
  "compare":          { pre: RET, hash: "#/compare/pkqg/0" },
  "cam-gate":         { pre: RET + `camStarted=false;`, hash: "#/sign/0/0" },
  "cam-blocked":      { pre: RET + `CAM='blocked';`, hash: "#/sign/0/0" },
  "cam-none":         { pre: RET + `CAM='none';`, hash: "#/sign/0/0" },
  "cam-loading":      { pre: RET + `CAM='loading';`, hash: "#/sign/0/0" },
  "cam-nohand":       { pre: RET + `CAM='nohand';`, hash: "#/sign/0/0" },
  "cam-off":          { pre: RET + `S.nocam=true;`, hash: "#/sign/0/0" },
  "quiz-intro":       { pre: RET, hash: "#/test/0", intro: true },
  "quiz-intro-name":  { pre: RET + `S.name='Shivashis';save();`, hash: "#/test/name", intro: true },
  "quiz-idle":        { pre: RET, hash: "#/test/0" },
  "quiz-holding":     { pre: RET, hash: "#/test/0", post: `ACTIONS.sign();` },
  "quiz-missed":      { pre: RET, hash: "#/test/0", post: `ACTIONS.misread();` },
  "quiz-stuck":       { pre: RET, hash: "#/test/0", post: `ACTIONS.misread();ACTIONS.misread();` },
  "quiz-hard-c":      { pre: RET, hash: "#/test/4", post: toC + `paint();` },
  "quiz-name-anna":   { pre: RET + `S.name='Anna';save();`, hash: "#/test/name" },
  "quiz-nocam":       { pre: RET + `S.nocam=true;`, hash: "#/test/0" },
  "result-lesson":    { pre: RET, hash: "#/test/0", post: `if(Q)Q.i=Q.order.length;paint();` },
  "result-name":      { pre: RET + `S.name='Anna';save();`, hash: "#/test/name", post: `if(Q)Q.i=Q.order.length;paint();` },
  "result-held":      { pre: RET, hash: "#/test/0", post: `heldNow.add('b');if(Q)Q.i=Q.order.length;paint();` },
  "course":           { pre: RET, hash: "#/course" },
  "me":               { pre: RET, hash: "#/me" },
  "back-home":        { pre: RET, hash: "#/" },
  "hi-invite":        { pre: RET, hash: "#/hi/anna" },
};
export async function scene(s, name, { settle = 120 } = {}) {
  const c = SCENES[name];
  await s.run(`(()=>{${c.pre};save();return true})()`);
  const h = c.hash.startsWith("#/") && !c.hash.includes("'") ? JSON.stringify(c.hash) : c.hash;
  await s.run(`new Promise((r)=>{const h=${h};if(location.hash===h){r(true);return}const done=()=>setTimeout(()=>r(true),60);addEventListener('hashchange',done,{once:true});location.hash=h;setTimeout(()=>r(true),600);})`);
  // A learner presses Start on the quiz's opening screen. The scenes that show that screen say so.
  await s.run(`(()=>{paint();${c.intro ? "" : "if(location.hash.startsWith('#/test/')&&window.Q&&Q.i===0&&!Q.begun)ACTIONS.begin();"}${c.post ?? ""}return true})()`);

  await sleep(settle);
}
