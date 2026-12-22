import { D, HANDS } from "../data";
import { ALL } from "../letters";
import { lessonOf, nextLesson, started } from "../progress";
import { colourOf, describe, list, rivalOf, U } from "../view";
import { shell } from "./common";
import { palm } from "./lesson";

export const letterPath = (letter: string) => `/alphabet/${letter}/`;
export const comparePath = (letters: string) => `/compare/${letters}/`;

function comparisons(letter?: string) {
  const pairs = D.CONTRASTS.filter((c) => !letter || c.letters.includes(letter));
  if (!pairs.length) return "";
  return `<section class="alike"><h2>Which letters look alike?</h2>
    <ul>${pairs.map(({ letters }) => `<li><a href="${comparePath(letters)}">${list(letters)}</a></li>`).join("")}</ul></section>`;
}

/* The way into the whole alphabet from a single letter. A full address, as it is also used on the letters' own pages. */
export function learnLine() {
  const i = nextLesson();
  return `<p class="whole">Want the whole alphabet? <a href="${i < 0 ? "/#/course" : `/#/sign/${i}/0`}">${started() ? "Continue" : "Start"} learning</a></p>`;
}

function illustration(l: string) {
  const src = import.meta.env.MODE === "production" ? `/hands/asl-${l}.svg` : HANDS[l];
  return `<img class="letter-art${l === "z" ? " fixed" : ""}" src="${src}" alt="ASL letter ${U(l)}" width="180" height="240">`;
}

function drawing(l: string) {
  return `<a class="tile ${colourOf(l)}" href="${letterPath(l)}">${illustration(l)}<b aria-hidden="true">${U(l)}</b></a>`;
}

export function chart() {
  return shell("chart", `<h1 class="title">ASL alphabet chart</h1>
    <p class="lead">Fingerspelling means spelling a word one letter at a time with your hand. The American Sign Language (ASL) alphabet has 26 letters. Hold 24 still and draw J and Z in the air.</p>
    <p>Choose a letter to see how to sign it. <a href="/#/course">Practise in lesson order</a></p>
    <ol class="letters">${ALL.map((l) => `<li>${drawing(l)}</li>`).join("")}</ol>
    ${comparisons()}`, "guide");
}

export function instruction(letters: string, title: string, answer: string) {
  const single = letters.length === 1;
  const practice = single ? `#/letter/${letters}` : `/#/compare/${letters}/0`;
  const rival = rivalOf(letters);
  const note = single
    ? `${palm(letters) ? `<p>${palm(letters)}</p>` : ""}
       ${rival ? `<p>${D.MISREADS[letters][rival]} <a href="${letterPath(rival)}">See ${U(rival)}</a>.</p>` : ""}
       ${D.MOTION[letters] ? "<p>Check this movement yourself. The camera only checks still letters.</p>" : ""}`
    : "";
  const figures = [...letters].map((l) => `<figure>
      ${single ? `<div class="tile ${colourOf(l)}">${illustration(l)}</div>` : drawing(l)}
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
    ${single ? comparisons(letters) : ""}
    <p><a href="/alphabet/">See all 26 letters</a> or <a href="/">spell your name in ASL</a>.</p>`, "guide");
}
