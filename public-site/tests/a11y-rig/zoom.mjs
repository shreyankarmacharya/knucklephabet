import { launch, scene, sleep } from "./lib.mjs";
const s = await launch(); await s.open();
const PROBE = `(() => {
  const vis = (e) => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e); return r.width > 0 && r.height > 0 && cs.visibility !== "hidden" && !e.closest("[hidden]") && !e.closest("details.mock") && !e.closest(".vh"); };
  const wide = [...document.querySelectorAll("main *, header *, footer *")].filter((e) => vis(e) && e.getBoundingClientRect().right > innerWidth + 1 && !e.closest("svg") && getComputedStyle(e).position !== "fixed").map((e) => e.tagName.toLowerCase() + "." + String(e.className).split(" ")[0]).slice(0, 4);
  const clipped = [...document.querySelectorAll("main *, header *, footer *")].filter((e) => { if (!vis(e) || !e.innerText?.trim()) return false; const cs = getComputedStyle(e); const hid = ["hidden", "clip"].includes(cs.overflowX) || ["hidden", "clip"].includes(cs.overflowY); return hid && (e.scrollWidth > e.clientWidth + 1 || e.scrollHeight > e.clientHeight + 1); }).map((e) => e.tagName.toLowerCase() + "." + String(e.className).split(" ")[0] + " '" + e.innerText.replace(/\\s+/g, " ").slice(0, 24) + "'").slice(0, 4);
  const tiny = [...document.querySelectorAll("a[href], button, input, summary")].filter((e) => vis(e) && !e.closest("details.mock") && (e.getBoundingClientRect().width < 24 || e.getBoundingClientRect().height < 24)).map((e) => (e.innerText || e.id).trim().slice(0, 20) + " " + Math.round(e.getBoundingClientRect().width) + "x" + Math.round(e.getBoundingClientRect().height)).slice(0, 4);
  const overBtn = [...document.querySelectorAll("a.btn, button.btn")].filter((e) => vis(e) && e.scrollWidth > e.clientWidth + 1).map((e) => e.innerText.slice(0, 20));
  return { phoneMode: phone(), sw: document.documentElement.scrollWidth, iw: innerWidth, overflowX: document.documentElement.scrollWidth - innerWidth, wide, clipped, tiny, overBtn,
    camera: !!document.querySelector(".mirror, .cam-state"), note: !!document.querySelector(".laptop-note"), pageH: document.documentElement.scrollHeight, h1: (document.querySelector("h1")?.innerText || "-").replace(/\\s+/g, " ").slice(0, 30) }; })()`;
const VIEWS = [
  ["laptop 1280x690 (100%)", 1280, 690, 1], ["laptop at 150% (853x460)", 853, 460, 1.5], ["laptop at 175% (731x394)", 731, 394, 1.75], ["laptop at 200% (640x345)", 640, 345, 2], ["laptop at 300% (427x230)", 427, 230, 3], ["laptop at 400% (320x172)", 320, 172, 4],
  ["phone 320x568", 320, 568, 2, true], ["phone 360x740", 360, 740, 3, true], ["phone 390x844", 390, 844, 3, true], ["phone 430x932", 430, 932, 3, true], ["phone landscape 844x390", 844, 390, 3, true], ["tablet 768x1024", 768, 1024, 2, true], ["tablet landscape 1024x768", 1024, 768, 2, true],
];
const SC = ["first-home", "lesson-b", "quiz-idle", "result-lesson", "course", "back-home", "me", "setup-intro"];
for (const [label, w, h, dsf, mob] of VIEWS) {
  await s.view(w, h, dsf, !!mob); await s.open(); await sleep(200);
  console.log("\n### " + label);
  for (const sc of SC) {
    await scene(s, sc, { settle: 200 }); const r = await s.run(PROBE);
    const bad = [];
    if (r.overflowX > 0) bad.push("SIDEWAYS SCROLL +" + r.overflowX + "px " + JSON.stringify(r.wide));
    if (r.clipped.length) bad.push("clipped " + JSON.stringify(r.clipped));
    if (r.tiny.length) bad.push("under 24px " + JSON.stringify(r.tiny));
    if (r.overBtn.length) bad.push("button text overflow " + JSON.stringify(r.overBtn));
    console.log(sc.padEnd(14), (r.phoneMode ? "PHONE-MODE" : "laptop-mode").padEnd(11), r.note ? "[laptop-note: camera practice withheld]" : "", bad.length ? "  <-- " + bad.join(" | ") : "ok");
  }
}
console.log("errors", s.errors); s.close();
