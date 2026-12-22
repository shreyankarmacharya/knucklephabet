import { D, HANDS } from "../data";
import { ALL } from "../letters";
import { lessonOf, nextLesson, started } from "../progress";
import { colourOf, describe, list, U } from "../view";
import { shell } from "./common";
import { palm } from "./lesson";

export const letterPath = (letter: string) => `/alphabet/${letter}/`;
export const comparePath = (letters: string) => `/compare/${letters}/`;

const pairLinks = (pairs: typeof D.CONTRASTS) =>
  pairs.length ? `<ul>${pairs.map(({ letters }) => `<li><a href="${comparePath(letters)}">${list(letters)}</a></li>`).join("")}</ul>` : "";

const comparisons = () => `<section class="alike"><h2>Which letters look alike?</h2>
    ${pairLinks(D.CONTRASTS)}</section>`;

/* Every look-alike found in testing for one letter, each with the one thing to check, then its comparison pages. */
function mixUps(l: string) {
  const misreads = Object.entries(D.MISREADS[l] || {});
  const links = pairLinks(D.CONTRASTS.filter((c) => c.letters.includes(l)));
  if (!misreads.length && !links) return "";
  return `<section class="alike"><h2>Easy to mix up with ${U(l)}</h2>
    ${misreads.length ? `<ul class="mix-ups">${misreads.map(([other, difference]) => `<li><p>${difference}</p><a href="${letterPath(other)}">See ${U(other)}</a></li>`).join("")}</ul>` : ""}
    ${links}</section>`;
}

/* The pictures images.mjs writes, shared with search results and social posts. */
export interface Picture {
  path: string;
  width: number;
  height: number;
  alt: string;
}
export const letterPicture = (l: string): Picture => ({
  path: `/images/asl-letter-${l}.png`, width: 1200, height: 900,
  alt: `Hand signing the letter ${U(l)} in American Sign Language (ASL), beside a capital ${U(l)}`,
});
export const CHART: Picture = {
  path: "/images/asl-alphabet-chart.png", width: 1700, height: 2200,
  alt: "American Sign Language (ASL) alphabet chart with a hand drawing of each of the 26 letters, A to Z",
};
const CHART_PDF = "/images/asl-alphabet-chart.pdf";

const printable = () => `<section class="printable" aria-labelledby="print-h"><h2 id="print-h">Printable chart</h2>
    <p>All 26 letters on one US Letter page, free to print.</p>
    <div class="actions flush"><a class="btn" href="${CHART_PDF}">Open the PDF</a><a class="btn line" href="${CHART.path}">Open the image</a></div>
    <img src="${CHART.path}" alt="${CHART.alt}" width="${CHART.width}" height="${CHART.height}" loading="lazy">
  </section>`;

/* The way into the whole alphabet from a single letter. A full address, as it is also used on the letters' own pages. */
export function learnLine() {
  const i = nextLesson();
  return `<p class="whole">Want the whole alphabet? <a href="${i < 0 ? "/#/course" : `/#/sign/${i}/0`}">${started() ? "Continue" : "Start"} learning</a></p>`;
}

function illustration(l: string, alt = `ASL letter ${U(l)}`) {
  const src = import.meta.env.MODE === "production" ? `/hands/asl-${l}.svg` : HANDS[l];
  return `<img class="letter-art${l === "z" ? " fixed" : ""}" src="${src}" alt="${alt}" width="180" height="240">`;
}

function drawing(l: string) {
  return `<a class="tile ${colourOf(l)}" href="${letterPath(l)}">${illustration(l)}<b aria-hidden="true">${U(l)}</b></a>`;
}

export function chart() {
  return shell("chart", `<h1 class="title">American Sign Language (ASL) alphabet chart</h1>
    <p class="lead">Fingerspelling means spelling a word one letter at a time with your hand. The American Sign Language (ASL) alphabet has 26 letters. Hold 24 still and draw J and Z in the air.</p>
    <p>Choose a letter to see how to sign it. <a href="/#/course">Practise in lesson order</a></p>
    <ol class="letters">${ALL.map((l) => `<li>${drawing(l)}</li>`).join("")}</ol>
    ${printable()}
    ${comparisons()}`, "guide");
}

export function instruction(letters: string, title: string, answer: string) {
  const single = letters.length === 1;
  const practice = single ? `#/letter/${letters}` : `/#/compare/${letters}/0`;
  const note = single
    ? `${palm(letters) ? `<p>${palm(letters)}</p>` : ""}
       ${D.MOTION[letters] ? "<p>Check this movement yourself. The camera only checks still letters.</p>" : ""}`
    : "";
  const figures = [...letters].map((l) => `<figure>
      ${single ? `<div class="tile ${colourOf(l)}">${illustration(l, `Hand signing the letter ${U(l)} in American Sign Language (ASL)`)}</div>` : drawing(l)}
      ${single ? "" : `<figcaption>${describe(l)}</figcaption>`}
    </figure>`).join("");
  return shell("guide", `<nav aria-label="Breadcrumb"><a href="/">Home</a> / <a href="/alphabet/">ASL alphabet</a> / ${list(letters)}</nav>
    <h1 class="title">${title}</h1>
    <p class="lead">${answer}</p>
    <div class="examples">${figures}<div class="directions">${note}
      <a class="btn" href="${practice}">Practise ${list(letters)}</a>
      ${D.MOTION[letters] ? "" : "<p>Use a laptop or desktop for camera practice. On a phone, follow the drawings.</p>"}
      ${single ? learnLine() : ""}
    </div></div>
    ${single ? mixUps(letters) : ""}
    <p><a href="/alphabet/">See all 26 letters</a> or <a href="/">spell your name in ASL</a>.</p>`, "guide");
}
