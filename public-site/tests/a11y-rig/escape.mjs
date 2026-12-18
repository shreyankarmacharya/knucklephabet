// Text from outside the site never becomes HTML. The pages are built from strings, so this puts markup into every way
// outside text gets in (the saved name, the name box, the address, the camera's error message), opens every page with it,
// and checks that none of it became an element or ran.
import { launch, sleep, suite } from "./lib.mjs";

const { check, finish, sessions } = suite();
const s = await launch();
sessions.push(s);
await s.view(1280, 800);
await s.send("Page.navigate", { url: s.url });
await sleep(1000);

const PAYLOAD = `"><img src=x id=pwn onerror="window.pwned=1"><b id=pwn2>`;
const P = JSON.stringify(PAYLOAD);
const ADDR = encodeURIComponent(PAYLOAD);
const learner = (more = "") =>
  `S.marks={b:'learned',l:'learned',w:'learned',a:'once',i:'once'};S.name=${P};S.setup=true;S.nocam=false;S.days={};camStarted=true;CAM='ready';${more}`;

const injected = () => s.run(`!!document.querySelector('#pwn, #pwn2') || !!window.pwned`);
// Each check starts clean, so one leak cannot fail every check after it.
const clean = () => s.run(`(()=>{window.pwned=0;return 1})()`);

async function visit(hash, pre = learner()) {
  await clean();
  await s.run(`(()=>{location.hash='#/';paint();${pre};save();return 1})()`);
  await sleep(100);
  await s.run(`(()=>{location.hash=${JSON.stringify(hash)};paint();return 1})()`);
  await sleep(200);
  return !(await injected());
}

// Every page, with the hostile name saved, and with it in each part of the address.
const pages = ["#/", "#/name", "#/course", "#/me", "#/privacy", "#/about", "#/sign/0/0", "#/sign/name/0", "#/test/name", "#/warm/review", "#/compare/mn/0"];
for (const hash of pages) check(`a saved name stays text on ${hash}`, await visit(hash));
const addresses = [`#/hi/${ADDR}`, `#/sign/name-${ADDR}/0`, `#/sign/${ADDR}/0`, `#/test/${ADDR}`, `#/warm/${ADDR}`, `#/compare/${ADDR}/0`, `#/spell/${ADDR}`, `#/${ADDR}`];
for (const hash of addresses) check(`the address stays text: ${hash.slice(0, 14)}...`, await visit(hash));

// What is typed into the name box, the spell form and the share form.
await visit("#/", learner("S.marks={};S.name='';"));
await s.run(`(()=>{const el=document.querySelector('#name');el.focus();return 1})()`);
await s.send("Input.insertText", { text: PAYLOAD });
await sleep(150);
check("typing into the name box stays text", !(await injected()));
await visit("#/me");
for (const id of ["another", "friend-home"]) {
  await clean();
  await s.run(`(()=>{const el=document.getElementById('${id}');el.value=${P};el.dispatchEvent(new Event('input',{bubbles:true}));el.form.requestSubmit();return 1})()`);
  await sleep(200);
  check(`submitting #${id} stays text`, !(await injected()));
}

// The camera's own error message, shown when it fails to start.
await visit("#/sign/0/0", learner("CAM='failed';"));
await clean();
await s.run(`(()=>{live.message=${P};paint();return 1})()`);
await sleep(150);
check("the camera's error message stays text", (await s.run(`!!document.querySelector('.cam-state')`)) && !(await injected()));

await finish();
