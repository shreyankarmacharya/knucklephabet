/* A letter to learn: the drawing and words on one side, the camera on the other. Also the look-alike pages and the
   first-run camera setup that comes before the first lesson. */
import { D } from "../data";
import { live } from "../live";
import { isDouble, isNameSet } from "../names";
import { known, tried } from "../progress";
import { redirectTo, type Page } from "../router";
import { screen } from "../screen";
import { studyKey, T, target } from "../step";
import { colourOf, describe, hand, hard, phone, rivalOf, TOOLS, U } from "../view";
import { cam, camOffBox, goOn, hintHtml, laptopNote, nohandTips, unavailable } from "./camera";
import { colourAt, isLesson, isMine, nameAddressRight, nameOf, needsSetup, PAIRS, pairLink, pick, setLetters, shell, strip } from "./common";

/* ---- Double letters: a small bounce or a slide, and the camera counts the letter once ---- */
const DOUBLE_TIP = "Double letters get a small bounce or a slide sideways. Either is fine, and the camera counts it once.";
/* For a letter the camera is not checking: drawn in the air, the camera off, or a phone. */
const DOUBLE_TIP_NO_CAMERA = "Double letters get a small bounce or a slide sideways. Either is fine.";

/* Recorded data: almost every letter is signed palm to the camera. */
const PALM: Record<string, string> = {
  g: "Back of your hand to the camera. Point across your body.",
  h: "Back of your hand to the camera. Point across your body.",
  p: "Palm down. Point down.",
  q: "Palm down. Point down.",
};
export const palm = (l: string) => (D.MOTION[l] ? "" : PALM[l] || "Palm to the camera.");

/* Z is the one drawing that never flips for a left hand, so it makes no promise to match. */
const MIRROR = "Drawn like a mirror, to match your hand in the camera.";

/** The lines under a letter's description, the same wherever the letter is taught. */
export const notes = (l: string) => [palm(l), D.TIPS[l], l === "z" ? "" : MIRROR].filter(Boolean).map((x) => `<p>${x}</p>`).join("");

const metBut = (c: { letters: string }, l: string) => [...c.letters].every((x) => x === l || tried(x));
/* Prefer the pair that holds the letter the camera confuses it with, so the link matches the "looks like" line above it. */
const pairFor = (l: string) => {
  const rival = rivalOf(l);
  return PAIRS.find((c) => c.letters.includes(l) && rival !== undefined && c.letters.includes(rival) && metBut(c, l)) || PAIRS.find((c) => c.letters.includes(l) && metBut(c, l));
};

/* ---- First run: why the camera, what stays private, can it see your hand. Shown once, before the browser's own prompt. ---- */
export function setupPage() {
  const on = live.state === "loading" || live.state === "ready" || live.state === "idle";
  const intro = `<h1>Before you start</h1>
    <ul class="why">
      <li><b>Why the camera</b><span>It reads the shape of your hand, so you get a reading as you sign.</span></li>
      <li><b>Your video stays here</b><span>It is read on your device. Nothing is recorded or sent anywhere.</span></li>
      <li><b>It can be wrong</b><span>It struggles with a few letters and never blocks you. You can always compare with the drawing and decide.</span></li>
    </ul>
    <div class="actions flush"><button class="btn" data-do="camon-setup">${on ? "Continue" : "Turn on the camera"}</button>${goOn}</div>`;
  const off = unavailable();
  const seenLine = !screen.handSeen ? "Looking for your hand" : live.nohand ? "I can't see your hand right now. You can still start." : "I can see your hand.";
  const view = `<figure class="mirror live"><div class="view"><div class="live-slot"></div>${live.nohand && !screen.handSeen ? nohandTips : ""}<div class="sim">${TOOLS ? '<button data-do="seen">Pretend my hand is seen</button>' : ""}</div></div><figcaption>${seenLine}</figcaption></figure>`;
  const check = `<h1>Hold up your hand</h1>
    <p class="lead">Near your shoulder, with your palm toward the camera.</p>
    <div class="check">${off || view}</div>
    <div class="actions flush">${screen.handSeen && !off ? `<button class="btn" data-do="setup-done">Start</button>` : ""}${off ? "" : goOn}</div>`;
  return shell("", `<div class="setup" data-view="setup${screen.setupStep}">${screen.setupStep === 0 ? intro : check}</div>`, "setup-page");
}

interface Side {
  l: string;
  passed: boolean;
  /** For a letter drawn in the air, what stands where the camera would be. Empty for a still letter. */
  moving: string;
  /** The ways on from here. */
  ways: string;
  /** The camera checks this letter here: not a phone, and not a letter drawn in the air. */
  checking: boolean;
}

/* The dark side of a letter page: the camera, or why there is none, plus the ways forward. */
export function youHtml({ l, passed, moving, ways, checking }: Side) {
  const noCam = screen.camOff;
  const camera = moving
    ? `<div class="moving">${moving}</div>`
    : phone()
      ? laptopNote()
      : noCam
        ? camOffBox(false)
        : cam();
  const selfBtn = checking && !passed && (hard(l) || noCam) ? `<button class="btn line" data-do="self">Mine matches the drawing</button>` : "";
  return `${camera}
    ${checking && T.missed && !noCam && !unavailable() ? hintHtml(l) : ""}
    ${selfBtn}
    ${ways}`;
}

/* ---- A letter: drawing and words on the left, camera on the right ---- */
export const lesson: Page = {
  prepare(set = "0", i = "0") {
    if (!nameAddressRight("sign", set, "/" + i)) return false;
    if (!isNameSet(set) && !isLesson(set)) return redirectTo("#/course");
    const letters = setLetters(set);
    const at = pick(i, letters.length);
    if (String(at) !== i) return redirectTo(`#/sign/${set}/${at}`);
    const l = letters[at];
    if (!needsSetup() && !phone() && !D.MOTION[l]) target(l, "study", studyKey());
    return true;
  },
  render(set = "0", i = "0") {
    if (needsSetup()) return setupPage();
    const letters = setLetters(set);
    const at = pick(i, letters.length);
    const isName = isNameSet(set);
    const word = isName ? nameOf(set) : [];
    const l = letters[at];
    const moving = !!D.MOTION[l];
    const checking = !phone() && !moving;
    const passed = checking && T.state === "passed";
    const last = at + 1 === letters.length;
    const href = !last ? `#/sign/${set}/${at + 1}` : !isName && moving ? "#/course" : "#/test/" + set;
    const label = !last ? "Next: " + U(letters[at + 1]) : moving && !isName ? "Done" : phone() ? "Finish" : "Now without looking";
    const rival = rivalOf(l);
    const pair = pairFor(l);
    const movingBox = moving
      ? `<p>${known(l) ? `You marked ${U(l)} yourself. The camera can't check a moving letter.` : "A moving letter. The camera can't check it, so you do."}</p><button class="btn" data-do="motion" data-arg="${l}" data-k="motion">${known(l) ? "Marked" : "I can draw it"}</button>`
      : "";
    const ways = `<a class="btn ${passed || moving ? "" : "line"}" href="${href}" data-k="next">${label}</a>`;
    return shell(
      "",
      `${strip(isName ? "Your word" : "Lesson letters", letters, at, (k) => `#/sign/${set}/${k}`, (x) => colourAt(set, x))}
    <div class="stage">
      <div class="ref ${colourAt(set, l)}">
        <h1 class="giant">Letter ${U(l)}</h1>
        ${hand(l, "big")}
        <div class="say">
          <p class="desc">${describe(l)}</p>
          ${notes(l)}
          ${rival ? `<p class="mixed">Looks a bit like ${U(rival)}. ${D.MISREADS[l][rival]}</p>` : ""}
          ${pair ? `<p>${pairLink(pair)}</p>` : ""}
          ${isName && isDouble(word, at) ? `<p class="mixed">${checking && !screen.camOff ? DOUBLE_TIP : DOUBLE_TIP_NO_CAMERA}</p>` : ""}
          ${isName && letters.slice(0, at).includes(l) ? `<p class="mixed">You met ${U(l)} earlier in ${isMine(word) ? "your name" : U(word.join(""))}. Sign it again here.</p>` : ""}
          ${checking && hard(l) && !screen.camOff && !passed ? `<p class="mixed">The camera often struggles with ${U(l)}, so you are the judge. If your hand matches the drawing, mark it yourself.</p>` : ""}
        </div>
      </div>
      <div class="you">${youHtml({ l, passed, checking, moving: movingBox, ways })}</div>
    </div>`,
      "lesson",
      true,
    );
  },
};

/* ---- Look-alikes on one page with the one difference, then sign each in turn ---- */
export const compare: Page = {
  prepare(pair = "", i = "0") {
    if (!PAIRS.some((x) => x.letters === pair)) return redirectTo("#/course");
    const letters = [...pair];
    const at = pick(i, letters.length);
    if (String(at) !== i) return redirectTo(`#/compare/${pair}/${at}`);
    if (!needsSetup() && !phone()) target(letters[at], "study", studyKey());
    return true;
  },
  render(pair = "", i = "0") {
    if (needsSetup()) return setupPage();
    const c = PAIRS.find((x) => x.letters === pair);
    if (!c) return "";
    const letters = [...pair];
    const at = pick(i, letters.length);
    const l = letters[at];
    const checking = !phone();
    const passed = checking && T.state === "passed";
    const last = at + 1 === letters.length;
    const href = last ? "#/course" : `#/compare/${pair}/${at + 1}`;
    const label = last ? "Done" : "Now sign " + U(letters[at + 1]);
    const ways = `<a class="btn ${passed ? "" : "line"}" href="${href}" data-k="next">${label}</a>`;
    return shell(
      "",
      `${strip("Look-alikes", letters, at, (k) => `#/compare/${pair}/${k}`, colourOf)}
    <div class="stage">
      <div class="ref ${colourOf(letters[0])}">
        <h1 class="giant">${letters.map(U).join(" or ")}</h1>
        <div class="hands" style="--n:${letters.length}">${letters.map((x, k) => `<figure ${k === at ? 'data-now="1"' : ""}>${hand(x, "big")}<figcaption>${U(x)}${k === at ? '<span class="vh">, the one to sign now</span>' : ""}</figcaption></figure>`).join("")}</div>
        <div class="say"><p class="desc">${c.difference}</p></div>
      </div>
      <div class="you">${youHtml({ l, passed, checking, moving: "", ways })}</div>
    </div>`,
      "lesson compare",
      true,
    );
  },
};
