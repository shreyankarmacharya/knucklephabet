import { launch, scene, sleep } from "./lib.mjs";
const s = await launch(); await s.view(1440, 780); await s.open();
await scene(s, "first-home");
for (const name of ["María", "Zoë", "Mary-Ann", "O'Neil", "Mary Ann", "Christopher", "Alexandria", "José", "Nguyễn", "李明", "123", "Siobhán", "Anne-Marie", "D'Angelo", "Renée"]) {
  await s.run(`(()=>{const i=document.getElementById('name'); i.focus(); i.select(); return 1})()`);
  await s.key(" "); // placeholder keystroke so select state is real
  await s.run(`(()=>{const i=document.getElementById('name'); i.value=''; i.focus(); return 1})()`);
  await s.type(name); await sleep(60);
  const r = await s.run(`({ typed: document.getElementById('name').value, shownLetters: [...document.querySelectorAll('#strip .col b')].map(b=>b.textContent).join(''), line: document.getElementById('line').textContent, fix: document.getElementById('fix')?.textContent, go: !document.getElementById('go').hidden })`);
  console.log(name.padEnd(13), "->", JSON.stringify(r));
}
// Enter with no usable letters
await s.run(`(()=>{const i=document.getElementById('name'); i.value=''; i.focus(); i.dispatchEvent(new Event('input',{bubbles:true})); return 1})()`);
await s.type("123"); await s.key("Enter"); await sleep(200);
console.log("Enter on '123' ->", await s.run(`JSON.stringify({hash: location.hash, msg: document.getElementById('line')?.textContent, fix: document.getElementById('fix')?.textContent, say: document.getElementById('say').textContent})`));
s.close();
