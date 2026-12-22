// Draws the share image for each letter and the printable chart into public/images, from the site's own drawings, font
// and tile colours. Run by hand with `npm run images` after a drawing changes, and commit what it writes.
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { LESSONS, MOTION } from "./src/content/lessons.ts";
import { launch } from "./tests/a11y-rig/lib.mjs";

const read = (path) => readFileSync(new URL(path, import.meta.url));
const data = (path, type) => `data:${type};base64,${read(path).toString("base64")}`;
const out = new URL("public/images/", import.meta.url);

const css = read("src/app.css").toString();
const colours = [1, 2, 3, 4, 5].map((n) => {
  const found = new RegExp(`--c${n}: light-dark\\((#[0-9a-f]{6})`).exec(css);
  if (!found) throw new Error(`--c${n} is missing from app.css`);
  return found[1];
});
const ALL = [..."abcdefghijklmnopqrstuvwxyz"];
const colourOf = (l) => colours[LESSONS.findIndex((group) => group.includes(l)) % colours.length];
const drawing = (l) => `<img src="${data(`src/assets/hands/${l.toUpperCase()}.svg`, "image/svg+xml")}" alt="">`;

const style = `
  @font-face { font-family: archivo; src: url("${data("src/assets/fonts/archivo.woff2", "font/woff2")}") format("woff2"); font-weight: 100 900; font-stretch: 62% 125%; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root { color-scheme: light; }
  body { overflow: hidden; color: #141210; font-family: archivo; -webkit-font-smoothing: antialiased; }
  img { display: block; width: 100%; height: 100%; min-height: 0; object-fit: contain; }
  b { font-weight: 900; font-stretch: 125%; line-height: 1; }`;

const letter = (l) => `<style>${style}
  body { width: 1200px; height: 900px; display: grid; grid-template-columns: 640px 1fr; grid-template-rows: 780px; padding: 60px; background: ${colourOf(l)}; }
  b { place-self: center; font-size: 360px; }
</style>${drawing(l)}<b>${l.toUpperCase()}</b>`;

const chart = `<style>${style}
  body { width: 1700px; height: 2200px; display: flex; flex-direction: column; gap: 40px; padding: 90px 80px 60px; background: #fff; }
  h1 { font-size: 76px; font-weight: 800; font-stretch: 115%; line-height: 1.1; text-align: center; }
  ol { flex: 1; min-height: 0; display: grid; grid-template-columns: repeat(6, 1fr); grid-template-rows: repeat(5, minmax(0, 1fr)); gap: 20px; list-style: none; }
  li { display: grid; grid-template-rows: minmax(0, 1fr) auto; justify-items: center; gap: 12px; padding: 18px 16px 14px; border: 3px solid #141210; border-radius: 18px; }
  li b { font-size: 56px; }
  li small { font-size: 26px; font-weight: 600; font-stretch: 100%; }
  li.note { grid-column: span 4; display: flex; align-items: center; justify-content: center; padding: 40px; border: 0; font-size: 44px; line-height: 1.4; text-align: center; text-wrap: balance; }
  p { font-size: 28px; text-align: right; }
</style><h1>American Sign Language alphabet</h1>
<ol>${ALL.map((l) => `<li>${drawing(l)}<b>${l.toUpperCase()}${MOTION[l] ? " <small>moves</small>" : ""}</b></li>`).join("")}<li class="note">J and Z move, so draw them in the air.</li></ol>
<p>knucklephabet.vercel.app</p>`;

const s = await launch();
const frameId = (await s.send("Page.getFrameTree")).result.frameTree.frame.id;

async function show(html, width, height) {
  await s.view(width, height);
  await s.send("Page.setDocumentContent", { frameId, html: `<!doctype html><html lang="en"><meta charset="utf-8">${html}</html>` });
  await s.run(`Promise.all([document.fonts.ready, ...[...document.images].map((i) => i.decode())]).then(() => true)`);
  // Anything spilling over the edge would be cut off without a word, so it stops the run instead.
  const size = await s.run(`[document.documentElement.scrollWidth, document.documentElement.scrollHeight]`);
  if (size[0] > width || size[1] > height) throw new Error(`Drawn at ${size.join("x")}, larger than ${width}x${height}`);
}

try {
  mkdirSync(out, { recursive: true });
  for (const l of ALL) {
    await show(letter(l), 1200, 900);
    await s.shot(new URL(`asl-letter-${l}.png`, out));
  }
  await show(chart, 1700, 2200);
  await s.shot(new URL("asl-alphabet-chart.png", out));
  // The same page on US Letter: at this scale 1700 by 2200 pixels is exactly 8.5 by 11 inches.
  const pdf = await s.send("Page.printToPDF", { paperWidth: 8.5, paperHeight: 11, marginTop: 0, marginBottom: 0, marginLeft: 0, marginRight: 0, printBackground: true, scale: 816 / 1700 });
  const bytes = Buffer.from(pdf.result.data, "base64");
  const pages = bytes.toString("latin1").match(/\/Type\s*\/Page\b/g)?.length;
  if (pages !== 1) throw new Error(`The chart PDF has ${pages} pages, not 1`);
  writeFileSync(new URL("asl-alphabet-chart.pdf", out), bytes);
  if (s.errors.length) throw new Error(s.errors.join("\n"));
  console.log("Wrote 26 letter images and the chart to public/images");
} finally {
  s.close();
}
