// Regression checks for bugs fixed after a QA pass on 2026-12-16. Each section names the behaviour it protects.
// Needs `npm run build:test` first. Point RIG_DIST at an older build to watch the same checks fail there.
import { FAKE_CAMERA, FIRST, launch, NOCAM, RET as LIB_RET, sleep, suite } from "./lib.mjs";

const { check, fail, finish, sessions } = suite();

// The quiz checks start with the camera not yet turned on.
const RET = LIB_RET.replace("camStarted=true", "camStarted=false");

async function open({ args = [], w = 1280, h = 800, mobile = false, real = false, scheme = "light" } = {}) {
  const s = await launch({ args });
  sessions.push(s);
  await s.view(w, h, 1, mobile);
  await s.media({ scheme });
  await s.send("Page.navigate", { url: s.url + (real ? "?camera=real" : "") });
  await sleep(1000);
  s.until = async (expr, ms = 20000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await s.run(`!!(${expr})`)) return true; await sleep(120); } return false; };
  // Sets the learner up, then opens a screen. Going through Home first starts the quiz fresh.
  s.go = async (hash, pre = RET, { intro = false } = {}) => {
    await s.run(`(()=>{location.hash='#/';paint();${pre};save();return 1})()`);
    await sleep(120);
    await s.run(`(()=>{location.hash=${JSON.stringify(hash)};paint();return 1})()`);
    // A learner presses Start on the quiz's opening screen.
    if (!intro && hash.startsWith("#/test/")) await s.run(`(()=>{if(location.hash.startsWith('#/test/')&&window.Q&&Q.i===0&&!Q.begun)ACTIONS.begin();return 1})()`);
    await sleep(200);
  };
  s.center = (sel) => s.run(`(()=>{const el=document.querySelector(${JSON.stringify(sel)});if(!el)return null;const r=el.getBoundingClientRect();return {x:Math.round(r.left+r.width/2),y:Math.round(r.top+r.height/2)}})()`);
  // Real mouse presses, so the browser counts clicks the way it does for a person: the second of a double-click has detail 2.
  s.mouse = async (x, y, clicks = 1) => {
    for (let n = 1; n <= clicks; n++) {
      await s.send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: n });
      await s.send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: n });
    }
    await sleep(150);
  };
  s.dblclick = async (sel) => { const p = await s.center(sel); if (!p) throw new Error("nothing at " + sel); await s.mouse(p.x, p.y, 2); };
  s.typeInto = async (sel, text) => {
    await s.run(`(()=>{const el=document.querySelector(${JSON.stringify(sel)});el.focus();el.select();return 1})()`);
    await s.send("Input.insertText", { text });
    await sleep(80);
  };
  return s;
}
const section = async (name, fn) => { console.log(`\n-- ${name}`); try { await fn(); } catch (e) { fail(); console.log(`FAIL  ${name} threw: ${e.message}`); } };

// ---------------------------------------------------------------- pretend camera, laptop
{
  const s = await open();

  await section("a double-click never lands on the next screen's button", async () => {
    for (const [w, h] of [[1366, 850], [1280, 720], [1440, 900]]) {
      await s.view(w, h);
      await s.go("#/sign/0/0", FIRST);
      await s.dblclick('[data-do="nocam"]');
      check(`first-visit "Continue without the camera" at ${w}x${h} does not turn the camera on`, await s.run(`S.nocam===true`));
    }
    await s.view(1280, 800);
    await s.go("#/test/name", NOCAM("{}", "I"));
    const before = await s.run(`JSON.stringify(S.marks)`);
    await s.dblclick('[data-do="peek"]');
    check('double-click on "Show me the drawing" gives no credit', (await s.run(`JSON.stringify(S.marks)`)) === before && (await s.run(`!!document.querySelector('.stuck')`)), await s.run(`JSON.stringify(S.marks)`));
    await s.go("#/test/name", NOCAM("{}", "I"));
    await s.mouse(...Object.values(await s.center('[data-do="peek"]')), 1);
    check("a single click still works", await s.run(`!!document.querySelector('.stuck')`));
  });

  await section("a stale tab cannot erase progress saved in another", async () => {
    await s.go("#/", NOCAM("{}", "Amy"));
    await s.run(`new Promise((r)=>{const f=document.createElement('iframe');f.id='other';f.src=location.href.split('#')[0];f.onload=()=>setTimeout(r,500);document.body.append(f)})`);
    await s.run(`S.marks={a:'once',m:'once',y:'once'};save()`);
    await sleep(400);
    await s.run(`document.getElementById('other').contentWindow.location.hash='#/me'`);
    await sleep(500);
    check("progress is still there after the other tab saved", (await s.run(`Object.keys(JSON.parse(localStorage.getItem('knucklephabet')).marks).sort().join('')`)) === "amy");
    check("the other tab took the newer progress", (await s.run(`Object.keys(document.getElementById('other').contentWindow.S.marks).sort().join('')`)) === "amy");
    await s.run(`document.getElementById('other').remove()`);
  });

  await section("passing a letter again never lowers it", async () => {
    await s.go("#/sign/0/0", RET + "S.nocam=true;");
    await s.run(`document.querySelector('[data-do="self"]').click()`);
    check("self-checking a learned letter keeps it learned", (await s.run(`S.marks.b`)) === "learned", await s.run(`S.marks.b`));
    await s.go("#/test/name", NOCAM("{b:'self'}", "B").replace("nocam=true", "nocam=false"));
    await s.run(`ACTIONS.sign()`);
    await sleep(2300);
    check("a self-checked letter stays self-checked after a camera pass", (await s.run(`S.marks.b`)) === "self", await s.run(`S.marks.b`));
  });

  await section("saying 'saved' only when it was", async () => {
    await s.go("#/me", RET);
    check("saved: the page says it is saved", await s.run(`document.body.innerText.includes('Saved in this browser only')`));
    await s.run(`Storage.prototype.setItem=function(){throw new DOMException('full','QuotaExceededError')}`);
    await s.run(`location.hash='#/course'`); await sleep(150);
    await s.run(`location.hash='#/me'`); await sleep(250);
    const text = await s.run(`document.querySelector('.fine').innerText`);
    check("not saved: the page says so, and does not claim it is saved", /not letting the site save/.test(text) && !/Saved in this browser only/.test(text), text.slice(0, 60));
  });
  s.close();
}

// A fresh browser, because the storage failure above cannot be undone in that page.
{
  const s = await open();

  await section("J and Z do not count toward 24", async () => {
    await s.go("#/", NOCAM("{j:'self',z:'self'}", "Sam"));
    const text = await s.run(`document.querySelector('.where p').innerText`);
    check("home counts only still letters", /0 of 24 letters met, 0 learned/.test(text), text);
  });

  await section("a pretend hold cannot give credit after Skip", async () => {
    await s.go("#/test/name", NOCAM("{}", "B").replace("nocam=true", "nocam=false"));
    const letter = await s.run(`T.letter`);
    await s.run(`ACTIONS.sign();ACTIONS.skip()`);
    await sleep(2400);
    check("the skipped letter earned nothing", (await s.run(`S.marks[${JSON.stringify(letter)}]`)) === undefined, await s.run(`JSON.stringify(S.marks)`));
  });

  await section("the same letter twice in a name keeps its own result", async () => {
    await s.go("#/test/name", NOCAM("{}", "Anna"));
    await s.run(`ACTIONS.skip();ACTIONS.peek();ACTIONS.self();ACTIONS.next();ACTIONS.peek();ACTIONS.self();ACTIONS.next()`);
    const tiles = await s.run(`[...document.querySelectorAll('.done .strip .col > span:last-child')].map(e=>e.textContent)`);
    check("ANNA: skip, self, self, self", JSON.stringify(tiles) === JSON.stringify(["Skipped", "Marked by you", "Marked by you", "Marked by you"]), JSON.stringify(tiles));
    await s.go("#/test/name", NOCAM("{}", "Aba"));
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next();S.nocam=false;paint();ACTIONS.sign()`); await sleep(2200);
    await s.run(`ACTIONS.next();ACTIONS.sign()`); await sleep(2200);
    await s.run(`ACTIONS.next()`);
    const aba = await s.run(`[...document.querySelectorAll('.done .strip .col > span:last-child')].map(e=>e.textContent)`);
    check("ABA: first A self-checked, B and last A passed", JSON.stringify(aba) === JSON.stringify(["Marked by you", "Passed", "Passed"]), JSON.stringify(aba));
  });

  await section("'Once more' does not show the answer first", async () => {
    await s.go("#/test/name", NOCAM("{}", "S"));
    await s.run(`ACTIONS.peek();ACTIONS.self();ACTIONS.next();ACTIONS.restart()`);
    await sleep(150);
    check("it starts again from the Start screen", await s.run(`!!document.querySelector('[data-do=begin]')`));
    await s.run(`ACTIONS.begin()`);
    await sleep(150);
    check("the drawing is hidden again", await s.run(`!document.querySelector('.stuck') && !!document.querySelector('.quiz')`));
  });

  await section("Back never starts a quiz for an empty or unsent name", async () => {
    await s.go("#/sign/name/0", NOCAM("{b:'self'}", ""));
    check("an empty name goes Home, not to B", (await s.run(`location.hash`)) === "#/", await s.run(`location.hash`));
    await s.go("#/test/name", NOCAM("{b:'self'}", ""));
    check("same for the quiz", (await s.run(`location.hash`)) === "#/", await s.run(`location.hash`));
    await s.go("#/name", NOCAM("{b:'self'}", "Ali"));
    await s.typeInto("#name", "BEA");
    check("typing a name does not change the saved one until it is sent", (await s.run(`S.name`)) === "Ali", await s.run(`S.name`));
    check("the typed text stays in the box", (await s.run(`document.getElementById('name').value`)) === "BEA");
    await s.run(`document.getElementById('go').click()`); await sleep(200);
    check('"Sign it with me" makes it the name', (await s.run(`S.name`)) === "BEA", await s.run(`S.name`));
  });

  await section("Enter and the button keep the same name", async () => {
    await s.go("#/name", NOCAM("{b:'self'}", "Ali"));
    await s.typeInto("#name", "D’Angelo");
    await s.run(`document.querySelector('form.ask').requestSubmit()`); await sleep(200);
    check("Enter keeps what was typed", (await s.run(`S.name`)) === "D’Angelo", await s.run(`S.name`));
  });

  await section("returning learners are told what changes, and old messages go", async () => {
    await s.go("#/", RET);
    await s.typeInto("#another", "Christopher");
    await s.run(`document.querySelector('form.card').requestSubmit()`); await sleep(200);
    const status = await s.run(`document.querySelector('form.card .status')?.textContent ?? ''`);
    check("a shortened name is explained first", (await s.run(`location.hash`)) === "#/" && /Showing the first 10 letters/.test(status), status);
    await s.run(`document.querySelector('form.card').requestSubmit()`); await sleep(200);
    check("the second press goes on", (await s.run(`location.hash`)) === "#/sign/name-christophe/0", await s.run(`location.hash`));
    await s.go("#/", RET);
    await s.typeInto("#friend-home", "Ella");
    await s.run(`document.querySelector('form.share').requestSubmit()`); await sleep(300);
    const said = await s.run(`document.querySelector('form.share .status')?.textContent ?? ''`);
    await s.typeInto("#friend-home", "Noah");
    check("an old link message goes when the name changes", said.length > 0 && (await s.run(`document.querySelector('form.share .status')?.textContent ?? 'x'`)) === "", said.slice(0, 40));
  });

  await section("redraws keep what was typed", async () => {
    await s.go("#/", RET);
    await s.typeInto("#another", "Ivy");
    await s.typeInto("#friend-home", "Anna");
    await s.run(`ACTIONS.handed();ACTIONS.theme()`);
    await sleep(150);
    check("both name drafts survive a redraw", (await s.run(`[document.getElementById('another').value, document.getElementById('friend-home').value].join('|')`)) === "Ivy|Anna");
    await s.run(`ACTIONS.return()`); await sleep(250);
    check("a reset clears them", (await s.run(`document.getElementById('another').value+document.getElementById('friend-home').value`)) === "");
    await s.go("#/test/0", RET);
    await s.run(`if(Q)Q.i=Q.order.length;paint()`);
    await s.run(`(()=>{const d=document.querySelector('details.remind');d.open=true;const t=d.querySelector('input[name=time]');t.value='13:45';return 1})()`);
    await s.run(`ACTIONS.handed()`);
    check("an open reminder form keeps its time", await s.run(`(()=>{const d=document.querySelector('details.remind');return d.open&&d.querySelector('input[name=time]').value==='13:45'})()`));
    await s.run(`ACTIONS.handed()`);
  });

  await section("empty states point somewhere real", async () => {
    await s.go("#/me", NOCAM("{j:'self',z:'self'}", "Sam"));
    const link = await s.run(`document.querySelector('.can ~ .actions .btn, .actions .btn')?.getAttribute('href')`);
    check("with only J and Z known, the button is not a dead Warm up", !/warm/.test(link ?? ""), link);
    await s.go("#/me", FIRST.replace("S.setup=false", "S.setup=true"));
    const heading = await s.run(`document.querySelector('.can h1').textContent`);
    const letters = heading.match(/Learn (.*) and your first words/)?.[1]?.replace(/ and /, ", ").split(", ").map((x) => x.toLowerCase()) ?? [];
    check("the first-words message names letters", letters.length > 0 && !/Three letters/.test(heading), heading);
    await s.go("#/me", FIRST.replace("S.setup=false", "S.setup=true") + `for(const l of ${JSON.stringify(letters)})S.marks[l]='self';`);
    check("learning exactly those letters does open words", await s.run(`document.querySelectorAll('.can li').length>0`));
  });

  await section("a mistyped link does not break the page", async () => {
    for (const hash of ["#/sign/3/r", "#/compare/as/b", "#/sign/1/0?x=1", "#/warm/9", "#/sign/9/9", "#/test/zz"]) {
      const before = s.errors.length;
      await s.go(hash, RET);
      await sleep(200);
      const ok = await s.run(`!!document.querySelector('#app main')`);
      check(`${hash} still shows a page`, ok && s.errors.length === before, s.errors.slice(before).join(" / "));
      if (hash === "#/warm/9") {
        for (let n = 0; n < 8 && (await s.run(`!!document.querySelector('.quiz')`)); n++) await s.run(`ACTIONS.skip()`);
        check("the warm-up from a bad number finishes", await s.run(`!!document.querySelector('.done')`) && s.errors.length === before);
      }
    }
  });

  await section("wording for one of something", async () => {
    await s.go("#/test/name", NOCAM("{}", "Jazz"));
    await s.run(`ACTIONS.skip();ACTIONS.peek();ACTIONS.self();ACTIONS.next();ACTIONS.skip()`);
    const lead = await s.run(`document.querySelector('.done .lead')?.textContent ?? ''`);
    check("skipped J and Z are not described as marked", lead === "", lead);
    await s.go("#/test/name", NOCAM("{}", "Z"));
    await s.run(`ACTIONS.drew();ACTIONS.next()`);
    const one = await s.run(`document.querySelector('.done .lead')?.textContent ?? ''`);
    check("one moving letter reads 'Z is drawn'", /^Z is drawn in the air, so you marked it yourself\.$/.test(one), one);
    await s.go("#/", FIRST.replace("S.setup=false", "S.setup=true") + "S.name='T';");
    await s.run(`location.hash='#/name';paint()`); await sleep(150);
    check("'1 different hand'", /1 different hand\./.test(await s.run(`document.getElementById('line').textContent`)), await s.run(`document.getElementById('line').textContent`));
    await s.go("#/", NOCAM("{c:'learned',a:'learned',t:'learned'}", "Sam"));
    const where = await s.run(`document.querySelector('.where p').textContent`);
    check("'1 word', not '1 words'", !/ 1 words/.test(where), where);
  });

  await section("advancing a quiz starts at the top of the next letter", async () => {
    await s.view(640, 400);
    await s.go("#/test/name", NOCAM("{}", "Anna"));
    await s.run(`ACTIONS.peek();ACTIONS.self();scrollTo(0, document.documentElement.scrollHeight)`);
    await sleep(100);
    await s.run(`ACTIONS.next()`);
    await sleep(150);
    const top = await s.run(`({y: scrollY, h1: Math.round(document.querySelector('.quiz > h1').getBoundingClientRect().top)})`);
    check("the new letter's heading is on screen", top.h1 >= 0 && top.h1 < 400, JSON.stringify(top));
    await s.view(1280, 800);
  });

  await section("a ten-letter name fits narrow windows", async () => {
    for (const [w, h] of [[360, 800], [320, 700]]) {
      await s.view(w, h);
      await s.go("#/test/name", NOCAM("{}", "Christophe"));
      const q = await s.run(`({doc: document.documentElement.scrollWidth, left: Math.round(document.querySelector('.spelled').getBoundingClientRect().left)})`);
      check(`quiz strip at ${w}`, q.doc <= w && q.left >= 0, JSON.stringify(q));
      await s.go("#/test/name", NOCAM("{}", "WWWWWWWWWW"));
      await s.run(`ACTIONS.skip()`);
      await sleep(150);
      const r = await s.run(`document.documentElement.scrollWidth`);
      check(`ten-W result at ${w}`, r <= w, String(r));
    }
    await s.view(1280, 800);
  });

  await section("a phone's Continue goes somewhere", async () => {
    await s.view(390, 844, 1, true);
    await s.go("#/", RET);
    const hrefs = await s.run(`[...document.querySelectorAll('.welcome .btn')].map(a=>a.getAttribute('href')+'|'+a.textContent)`);
    check("no button leads to the laptop-only warm-up", hrefs.every((h) => !h.includes("#/warm")) && hrefs.some((h) => h.includes("#/sign/")), JSON.stringify(hrefs));
    await s.go("#/warm/review", RET);
    check('the laptop notice goes back to the hands, not to the same Home', (await s.run(`document.querySelector('.done .btn').getAttribute('href')`)) === "#/course");
    await s.view(1280, 800, 1, false);
    await sleep(150);
    check("the phone warning closes once the device is a laptop again", await s.run(`!document.getElementById('phone-notice').open`));
  });

  await section("honest camera words", async () => {
    await s.go("#/sign/0/0", FIRST);
    await s.run(`ACTIONS['camon-setup']();ACTIONS.seen();CAM='nohand';paint()`);
    const cap = await s.run(`document.querySelector('.setup figcaption').textContent`);
    check("setup does not say it sees a hand when it does not", /can't see your hand/.test(cap), cap);
  });

  await section("the quiz waits for the Start button", async () => {
    await s.go("#/test/0", RET, { intro: true });
    check("the quiz opens on a Start screen, not on a letter", await s.run(`!!document.querySelector('[data-do=begin]') && !document.querySelector('.quiz') && document.querySelector('main h1').textContent==='Now without looking'`));
    check("the title says so for the tab and screen readers", (await s.run(`document.title`)).startsWith("Now without looking"));
    check("no hold can start before Start", await s.run(`(()=>{ACTIONS.sign();const holding=T.state==='holding';return !document.querySelector('.quiz')&&holding===true})()`) === true);
    await s.go("#/test/0", RET, { intro: true });
    await s.run(`document.querySelector('[data-do=begin]').click()`);
    await sleep(150);
    check("pressing Start shows the first letter", await s.run(`!!document.querySelector('.quiz > h1') && !document.querySelector('[data-do=begin]')`));
    check("focus lands on the letter's heading", (await s.run(`document.activeElement.tagName`)) === "H1", await s.run(`document.activeElement.tagName`));
    await s.go("#/test/name", NOCAM("{}", "Shivashis"), { intro: true });
    const lead = await s.run(`document.querySelector('.setup .lead').textContent`);
    check("a name quiz says it is the name", /Spell your name from memory/.test(lead), lead);
  });

  await section("after the name quiz the learner lands on their home with the moment on top", async () => {
    await s.go("#/test/name", NOCAM("{}", "Shivashis"));
    await s.run(`(()=>{Q.how={0:'pass',1:'pass',2:'pass',3:'pass',4:'pass',5:'pass',6:'pass',7:'pass',8:'pass'};Q.i=Q.order.length;paint();return 1})()`);
    await sleep(200);
    check("one h1, the moment", (await s.run(`document.querySelectorAll('main h1').length`)) === 1 && /You just spelled SHIVASHIS/.test(await s.run(`document.querySelector('main h1').textContent`)));
    check("the whole name is shown", (await s.run(`document.querySelectorAll('.band .col').length`)) === 9);
    check("the next step and the alphabet map are there", await s.run(`!!document.querySelector('.welcome.sub h2') && document.querySelectorAll('.abc li').length === 26`));
    check("Once more, spell another name and share are there", await s.run(`!!document.querySelector('[data-do=restart]') && !!document.querySelector('[data-form=spell]') && !!document.querySelector('[data-form=share]')`));
    check("no page is marked as the current one", await s.run(`!document.querySelector('nav [aria-current]')`));
    await s.run(`document.querySelector('[data-do=restart]').click()`);
    await sleep(200);
    check("Once more starts the quiz from its Start screen", await s.run(`!!document.querySelector('[data-do=begin]')`));
  });

  await section("the name lesson follows the whole name, repeats included", async () => {
    await s.go("#/sign/name/0", NOCAM("{}", "Shivashis"));
    const steps = await s.run(`[...document.querySelectorAll('.word-strip a')].map(a=>a.textContent).join('')`);
    check("Shivashis has nine steps, in order", steps === "SHIVASHIS", steps);
    await s.go("#/sign/name/5", NOCAM("{}", "Shivashis"));
    const note = await s.run(`[...document.querySelectorAll('.say .mixed')].map(e=>e.textContent).join(' | ')`);
    check("the second S says it was met earlier", /You met S earlier/.test(note) && (await s.run(`document.querySelector('h1.giant').textContent`)) === "Letter S", note);
    await s.go("#/sign/name/0", NOCAM("{}", "Shivashis"));
    check("the first S does not", !(await s.run(`document.querySelector('.say').textContent.includes('You met')`)));
    await s.go("#/sign/name/2", NOCAM("{}", "Anna"));
    const anna = await s.run(`[...document.querySelectorAll('.word-strip a')].map(a=>a.textContent).join('')`);
    check("ANNA is A, N, A: the double N is one step", anna === "ANA", anna);
    await s.go("#/", FIRST.replace("S.setup=false", "S.setup=true") + "S.name='Shivashis';");
    await s.run(`location.hash='#/name';paint()`); await sleep(150);
    const hrefs = await s.run(`[...document.querySelectorAll('#strip a')].map(a=>a.getAttribute('href').split('/').pop()).join(',')`);
    check("each tile on the home strip opens its own step", hrefs === "0,1,2,3,4,5,6,7,8", hrefs);
    await s.go("#/sign/name/8", NOCAM("{}", "Shivashis"));
    check("the last step leads to the quiz", (await s.run(`document.querySelector('[data-k=next]').getAttribute('href')`)) === "#/test/name-shivashis");
  });

  await section("letter tiles use the typed name", async () => {
    await s.go("#/", FIRST.replace("S.setup=false", "S.setup=true"));
    await s.typeInto("#name", "Ana");
    await s.run(`document.querySelectorAll('#strip a')[1].click()`); await sleep(200);
    check("clicking the N tile opens N of the typed name", (await s.run(`location.hash`)) === "#/sign/name-ana/1" && (await s.run(`S.name`)) === "Ana", await s.run(`location.hash+' '+S.name`));
  });

  await section("a redirect to Home still moves focus there", async () => {
    await s.go("#/sign/name/0", NOCAM("{b:'self'}", ""));
    check("focus is on the main area, not the page body", (await s.run(`document.activeElement.id`)) === "main", await s.run(`document.activeElement.tagName+'#'+document.activeElement.id`));
  });

  await section("an open section does not move onto the Mockup menu", async () => {
    await s.go("#/test/0", RET);
    await s.run(`if(Q)Q.i=Q.order.length;paint();document.querySelector('details.remind').open=true`);
    await s.run(`S.reminded=true;save();paint()`);
    await sleep(150);
    check("the reminder box is gone and the menu stayed shut", await s.run(`!document.querySelector('details.remind') && document.querySelector('details.mock').open===false`));
  });

  // Follow-up 13 reversed this: a quiz is for the name in its own address, so another tab choosing a name leaves it alone.
  await section("another tab renaming the learner mid-quiz", async () => {
    await s.go("#/test/name", NOCAM("{}", "Ana"));
    await s.run(`(()=>{const v=JSON.parse(localStorage.getItem('knucklephabet'));v.name='Bob';localStorage.setItem('knucklephabet',JSON.stringify(v));dispatchEvent(new StorageEvent('storage',{key:'knucklephabet'}))})()`);
    await sleep(250);
    await s.run(`ACTIONS.begin()`);
    await sleep(150);
    const q = await s.run(`({label:document.querySelector('.spelled')?.getAttribute('aria-label')??'',order:Q?Q.order.join(''):''})`);
    check("the quiz keeps its own name", /ANA/.test(q.label) && [...q.order].sort().join("") === "aan", JSON.stringify(q));
  });

  await section("a phone that has met every letter", async () => {
    await s.view(390, 844, 1, true);
    await s.go("#/me", NOCAM("{}", "Sam") + `for(const g of D.LESSONS)for(const l of g)S.marks[l]='self';`);
    const href = await s.run(`document.querySelector('.actions .btn').getAttribute('href')`);
    check("You can spell offers the hands, not Continue to lesson one", href === "#/course", href);
    await s.view(1280, 800, 1, false);
  });

  s.close();
}

// ---------------------------------------------------------------- dark mode contrast
{
  const s = await open({ scheme: "dark" });
  const PAGEFN = `(() => {
    const parse = (c) => { let m = c.match(/^rgba?\\(([^)]+)\\)/); if (m) { const p = m[1].split(/[ ,\\/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p[3] ?? 1 }; }
      m = c.match(/^color\\(srgb ([^)]+)\\)/); if (m) { const p = m[1].split(/[ \\/]+/).filter(Boolean).map(Number); return { r: p[0] * 255, g: p[1] * 255, b: p[2] * 255, a: p[3] ?? 1 }; } return null; };
    const over = (t, b) => ({ r: t.r * t.a + b.r * (1 - t.a), g: t.g * t.a + b.g * (1 - t.a), b: t.b * t.a + b.b * (1 - t.a), a: 1 });
    const lum = ({ r, g, b }) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); }; return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b); };
    window.__bg = (el) => { let bg = { r: 20, g: 18, b: 16, a: 1 }; const chain = []; for (let e = el; e; e = e.parentElement) chain.unshift(e);
      for (const e of chain) { const c = parse(getComputedStyle(e).backgroundColor); if (c && c.a > 0) bg = over(c, bg); } return bg; };
    window.__ratio = (fgEl, bgEl) => { const bg = window.__bg(bgEl); const fg = over(parse(getComputedStyle(fgEl).color), bg); const x = lum(fg), y = lum(bg); return +((Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05)).toFixed(2); };
    return 1; })()`;
  await s.run(PAGEFN);
  const reinject = async () => { await s.run(PAGEFN); };

  await section("the camera fallback is readable in dark mode", async () => {
    await s.go("#/sign/0/0", FIRST);
    await s.run(`ACTIONS['camon-setup']()`);
    await reinject();
    for (const state of ["blocked", "none", "loading", "failed"]) {
      await s.run(`live.message='NotReadableError: the camera is busy';CAM=${JSON.stringify(state)};paint()`);
      await sleep(100);
      const r = await s.run(`[...document.querySelectorAll('.check .cam-state .btn, .check .cam-state .detail')].map(e=>[e.className.split(' ').join('.'),window.__ratio(e,e)])`);
      const worst = Math.min(...r.map((x) => x[1]), 99);
      // The pretend loading screen has no buttons; the real one has an off button, which takes the same rule.
      check(`${state}: every button and detail line is at least 4.5 to 1`, (r.length > 0 || state === "loading") && worst >= 4.5, JSON.stringify(r));
    }
  });

  await section("the quiz prompt stays readable as the colour rises", async () => {
    await s.go("#/test/name", NOCAM("{}", "Abcde").replace("nocam=true", "nocam=false"));
    await reinject();
    for (let n = 0; n < 5; n++) {
      await s.run(`ACTIONS.sign()`);
      await s.run(`document.querySelector('.flood').getAnimations().forEach(a=>{a.pause();a.currentTime=1990})`);
      const r = await s.run(`({letter:T.letter, h1: window.__ratio(document.querySelector('.quiz > h1'), document.querySelector('.flood')), hush: window.__ratio(document.querySelector('.quiz .hush')||document.querySelector('.quiz > h1'), document.querySelector('.flood'))})`);
      check(`${r.letter.toUpperCase()} at the end of a hold: letter ${r.h1} to 1`, r.h1 >= 4.5 && r.hush >= 4.5, JSON.stringify(r));
      await s.run(`ACTIONS.skip()`);
      await sleep(100);
    }
  });
  s.close();
}

// ---------------------------------------------------------------- real camera (Chrome's fake one)
{
  const s = await open({ args: FAKE_CAMERA, real: true });
  const fetchLog = [];
  await s.send("Network.enable");
  const own = new URL(s.url).host;
  const requestById = new Map();
  s.on("Network.requestWillBeSent", (p) => { if (!/^(data|blob):/.test(p.request.url) && new URL(p.request.url).host !== own) fetchLog.push(p.request.method + " " + p.request.url); requestById.set(p.requestId, p.request.url); });

  await section("nothing leaves the device", async () => {
    await s.go("#/sign/0/0", RET);
    await s.run(`ACTIONS.camgo()`);
    check("camera starts", await s.until(`live.state==='ready'`));
    await sleep(1200);
    await s.run(`ACTIONS.nocam()`); await sleep(1500);
    await s.run(`ACTIONS.camon()`); await s.until(`live.state==='ready'`); await sleep(1000);
    await s.run(`ACTIONS.nocam()`); await sleep(1500);
    check("no request to any other server", fetchLog.length === 0, fetchLog.join(" ; "));
  });

  await section("turning the camera off ends a hold and a wrong-letter wait", async () => {
    await s.go("#/test/name", RET + "S.name='Cab';");
    await s.run(`ACTIONS.camgo()`);
    check("camera ready", await s.until(`live.state==='ready'`));
    await s.run(`(()=>{const t=T.letter;onReading({letter:t},performance.now());return 1})()`);
    check("a hold started", await s.run(`T.state==='holding'`));
    await s.run(`ACTIONS.nocam()`);
    await sleep(300);
    check("turning the camera off ends the hold", await s.run(`T.state!=='holding' && document.querySelector('.quiz')?.dataset.state!=='holding'`), await s.run(`T.state`));
    await s.run(`ACTIONS.camon()`);
    check("camera ready again", await s.until(`live.state==='ready'`));
    await s.run(`ACTIONS.nocam()`);
    // A wrong letter seen before the camera went off must not count toward a miss after it comes back.
    await s.go("#/test/name", RET + "S.name='Cab';");
    await s.run(`ACTIONS.camon()`);
    await s.until(`live.state==='ready'`);
    const wrong = await s.run(`T.letter==='x'?'y':'x'`);
    // One synchronous step: the fake camera's own blank frames would otherwise reset the wait before the check.
    const forgot = await s.run(`(()=>{onReading({letter:${JSON.stringify(wrong)}},performance.now());const before=window.wrong.letter;ACTIONS.nocam();return [before,window.wrong.letter]})()`);
    check("a wrong letter being waited on is forgotten when the camera goes off", forgot[0] === wrong && forgot[1] === null, JSON.stringify(forgot));
  });

  await section("a live miss shows its hint at once", async () => {
    await s.go("#/test/name", RET + "S.name='Cab';");
    await s.run(`ACTIONS.camgo()`);
    await s.until(`live.state==='ready'`);
    await s.until(`T.letter==='c'`);
    // One synchronous step: the fake camera keeps sending its own empty readings between separate calls.
    const result = await s.run(`(()=>{const t=performance.now();onReading({letter:'f'},t);onReading({letter:'f'},t+4100);return {state:T.state,hint:document.querySelector('.hint')?.textContent??null}})()`);
    check("the C hint is on screen right after the miss", result.state === "missed" && !!result.hint, JSON.stringify(result));
    await s.run(`ACTIONS.nocam()`);
  });

  await section("the page tells the truth about the camera", async () => {
    await s.go("#/sign/0/0", RET);
    await s.run(`live.state='loading';paint()`);
    check("the header does not say 'on' while it is only starting", await s.run(`document.querySelector('.cam-chip')?.textContent.startsWith('Camera is starting')`));
    await s.run(`live.state='off';paint()`);
    await s.go("#/sign/0/0", RET);
    await s.run(`ACTIONS.camgo()`);
    await s.until(`live.state==='ready'`);
    await s.run(`turnOff()`);
    await sleep(100);
    await s.run(`dispatchEvent(new PageTransitionEvent('pageshow',{persisted:true}))`);
    await sleep(200);
    check("coming back from the browser's cache does not show a frozen 'camera on'", await s.run(`!document.querySelector('.cam-chip') && !document.querySelector('.live-slot') && document.querySelector('.cam-state h2')?.textContent==='Ready when you are'`));
  });

  check("no script errors in the real-camera pass", s.errors.length === 0, JSON.stringify(s.errors));
  s.close();
}

// A fresh browser: the library only fails to restart if it had not started before, which is how a first visit meets a dropped connection.
{
  const s = await open({ args: FAKE_CAMERA, real: true });
  await section("Try again recovers after a dropped download", async () => {
    await s.send("Network.enable");
    await s.go("#/sign/0/0", RET);
    await s.send("Network.setBlockedURLs", { urls: ["*.wasm*"] });
    await s.run(`ACTIONS.camgo()`);
    check("the first start fails while blocked", await s.until(`live.state==='failed'`, 20000));
    await s.send("Network.setBlockedURLs", { urls: [] });
    await s.run(`ACTIONS.camretry()`);
    check("Try again then reaches ready", await s.until(`live.state==='ready'`, 20000), await s.run(`live.state+' '+live.message`));
    await s.run(`ACTIONS.camretry()`);
    check("and again, and again after an off and on", await s.until(`live.state==='ready'`, 20000));
  });
  s.close();
}

await finish();
