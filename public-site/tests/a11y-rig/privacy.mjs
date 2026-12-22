/* The first-visit privacy popup. Every other script keeps it from opening, so it is checked here. */
import { launch, sleep, suite } from "./lib.mjs";

const t = suite();
const s = await launch({ privacy: true });
t.sessions.push(s);

const isOpen = (id) => s.run(`document.getElementById("${id}").open`);
const press = async (key) => { await s.key(key); await sleep(200); };
const go = async (path) => { await s.send("Page.navigate", { url: s.url + path }); await sleep(700); };
const freshVisit = async (path = "") => { await go(path); await s.run("localStorage.clear()"); await go(path); };

await s.view(1280, 800);
await freshVisit();
t.check("opens on a first visit", await isOpen("privacy-notice"));
t.check("focus starts on Got it", (await s.run("document.activeElement.textContent")) === "Got it");
await press("Enter");
t.check("Got it closes it", !(await isOpen("privacy-notice")));
t.check("focus goes to the page", (await s.run("document.activeElement.id")) === "main");
await go("");
t.check("stays closed on the next visit", !(await isOpen("privacy-notice")));

await freshVisit();
await press("Escape");
await go("");
t.check("Escape counts as having seen it", !(await isOpen("privacy-notice")));

await freshVisit();
await s.run(`document.querySelector("#privacy-notice a").click()`);
await sleep(700);
t.check("Read the details opens the privacy page", (await s.run("location.pathname")) === "/privacy/");
await go("");
t.check("and the popup does not come back", !(await isOpen("privacy-notice")));

await freshVisit("privacy/");
t.check("no popup when arriving on another page", !(await isOpen("privacy-notice")));

await s.view(390, 844, 1, true);
await freshVisit();
t.check("on a phone the laptop warning comes first, alone", (await isOpen("phone-notice")) && !(await isOpen("privacy-notice")));
await press("Escape");
t.check("then the privacy popup", !(await isOpen("phone-notice")) && (await isOpen("privacy-notice")));

t.check("no script errors", !s.errors.length, s.errors);
await t.finish();
