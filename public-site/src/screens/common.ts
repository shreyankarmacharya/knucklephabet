/* What several screens share: the page around every screen, names in addresses, colours and the letter strips. */
import { D } from "../data";
import { unique } from "../letters";
import { live } from "../live";
import { collapse, isNameSet, nameLetters, nameSet, setName, slots } from "../names";
import { pickWarmUp, today } from "../spacing";
import { S, started, STILL, storage, tried, update } from "../progress";
import { redirectTo } from "../router";
import { colourOf, hand, handSwitch, list, phone, U } from "../view";

/* The saved name: what Home offers. A lesson or quiz for a name carries its own letters in its address instead. */
export const myName = () => nameLetters(S.name);
/* A word from "You can spell" is spelled the same way as a name, but it is only "your name" when it is the learner's. */
export const isMine = (word: string[]) => word.join("") === myName().join("");
/** The letters of a name lesson or quiz, from its address. */
export const nameOf = (set: string) => setName(set) ?? myName();
/** Makes `raw` the learner's name, as the newest choice. */
export const chooseName = (raw: string) =>
  update((s) => {
    s.name = raw;
    s.at = { ...s.at, name: Date.now() };
  });

/* A link typed by hand can carry anything in place of a number. */
export const pick = (i: string, n: number) => {
  const k = Number.parseInt(i, 10);
  return Number.isNaN(k) ? 0 : Math.min(Math.max(k, 0), n - 1);
};

/* In a name a letter keeps the colour of its first place, so S stays the same colour from the home screen to the quiz. */
export const nameColour = (l: string, word: string[]) => "c" + ((unique(word).indexOf(l) % 5) + 1);
export const colourAt = (set: string, l: string) => (isNameSet(set) ? nameColour(l, nameOf(set)) : colourOf(l));

export const needsSetup = () => !phone() && !S.setup && !started();
/* Warm-up: letters waiting for their second pass first, then self-checked, then learned, the least recently practised first. */
export const warmLetters = () => pickWarmUp(S, STILL, today());

/* ---- Addresses: a lesson by its number, or a name ---- */
export const setLetters = (set: string) => (isNameSet(set) ? collapse(nameOf(set)) : [...(isLesson(set) ? D.LESSONS[Number(set)] : D.LESSONS[0])]);

/* A lesson is named by its number, written plainly. "00", "1x" or "warm" typed into the address is not one. */
export const isLesson = (set: string) => /^(0|[1-9]\d*)$/.test(set) && Number(set) < D.LESSONS.length;

/* A name lesson or quiz is always for the name in its own address. An older address with only "name" in it, or one
   typed by hand with accents or capitals, is put in that form first. True when the address is already right. */
export function nameAddressRight(page: string, set: string, rest = "") {
  if (!isNameSet(set)) return true;
  const letters = nameOf(set);
  const right = letters.length ? `#/${page}/${nameSet(letters)}${rest}` : "#/";
  return right === location.hash || redirectTo(right);
}

/* ---- Look-alikes: the contrast pairs, taught side by side ---- */
export const PAIRS = D.CONTRASTS;
export const pairLink = (c: { letters: string }) => `<a class="compare-link" href="#/compare/${c.letters}/0">Compare ${list(c.letters)} side by side</a>`;

/* Private windows and a full disk refuse to save. Every screen says so, instead of letting someone believe their progress is kept. */
const saveNote = () => (storage.ok ? "" : `<p class="save-off">This browser is not letting the site save, so your progress will be gone when you close the page.</p>`);

/** The header, the save warning and the footer around a screen. `current` names the page the nav marks as current. */
export function shell(current: string, body: string, cls = "", fill = false) {
  const reference = import.meta.env.SSR || location.pathname !== "/";
  const link = (href: string, name: string, key: string) => `<a href="${href}" ${current === key ? 'aria-current="page"' : ""}>${name}</a>`;
  const on = live.state === "loading" || live.state === "ready" || live.state === "idle";
  const chip = live.state === "loading" ? "Camera is starting. Turn it off" : live.state === "idle" ? "Camera is on only when you sign. Turn it off" : "Camera is on. Turn it off";
  return `<header class="top">
    <a class="brand" href="${reference ? "/" : "#/"}">Knucklephabet</a>
    <nav aria-label="Pages">${link(reference ? "/" : "#/", "Home", "home")}${reference ? link("/alphabet/", "All 26", "chart") : link("#/course", "All 26", "course")}${link(reference ? "/#/me" : "#/me", "You can spell", "me")}</nav>
    ${on ? `<button class="cam-chip" data-do="nocam">${chip}</button>` : ""}
  </header>
  ${saveNote()}
  <main id="main" tabindex="-1" class="${cls}" ${fill ? "data-fill" : ""}>${body}</main>
  <footer>${handSwitch()}<span>Video never leaves your device</span><a href="/alphabet/">ASL alphabet chart</a><a href="/about/">About</a><a href="/privacy/">Privacy</a></footer>`;
}

/** A word's letters as tiles, each opening its own step of the name, or shown without links. */
export function columns(letters: string[], link = true) {
  if (!letters.length) return `<p class="empty">Type a letter and a hand appears.</p>`;
  // Each tile opens the step for its own place in this name, so a repeated letter has a step of its own, and the tile
  // opens this name even in a new tab, before it is sent.
  const place = slots(letters);
  const set = nameSet(letters);
  return letters
    .map((l, i) => {
      const note = place[i] === place[i - 1] ? (D.MOTION[l] ? "Double: draw it twice" : "Double: bounce or slide") : tried(l) ? "You know it" : "New to you";
      const inner = `<b>${U(l)}</b>${hand(l, "", link ? "" : "Handshape for " + U(l))}<span>${note}</span>`;
      const cls = `col ${nameColour(l, letters)}`;
      return link ? `<a class="${cls}" href="#/sign/${set}/${place[i]}">${inner}</a>` : `<div class="${cls}">${inner}</div>`;
    })
    .join("");
}

/** The row of letters at the top of a lesson, the current one marked. */
export function strip(label: string, letters: string[], at: number, hrefFor: (i: number) => string, colourFor: (l: string) => string) {
  return `<ol class="word-strip" aria-label="${label}">${letters
    .map((l, i) => `<li><a href="${hrefFor(i)}" ${i === at ? `aria-current="step" class="${colourFor(l)}"` : ""}>${U(l)}</a></li>`)
    .join("")}</ol>`;
}

/* Fill the screen below the header so the main action never needs a scroll on a laptop. */
export function fit() {
  document.querySelectorAll<HTMLElement>("[data-fill]").forEach((el) => {
    el.style.minHeight = "";
    if (!phone()) el.style.minHeight = `calc(100svh - ${Math.round(el.getBoundingClientRect().top + scrollY)}px)`;
  });
}
