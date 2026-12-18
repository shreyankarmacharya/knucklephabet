/* Home: a name box for a first visit, a way back in for a returning learner. Also the whole alphabet, what the learner
   can spell, and the page a friend opens from a link with their name in it. */
import { D } from "../data";
import { ALL, unique } from "../letters";
import { fromAddress, nameLetters, nameNote, nameSet } from "../names";
import { count, known, lessonOf, met, nextLesson, S, started, storage, tried } from "../progress";
import { redirectTo, type Page } from "../router";
import { screen } from "../screen";
import type { Quiz } from "../step";
import { colourOf, esc, hand, list, phone, plural, U } from "../view";
import { spellableWords } from "../words";
import { columns, myName, PAIRS, shell, warmLetters } from "./common";
import { finale, heldNote, moreCards, reminderBox } from "./results";

const spellable = () => spellableWords(tried);
/** What the name box shows: what is typed, or the saved name. */
const typed = () => screen.nameDraft ?? S.name;

export function nameLine(letters = myName()) {
  const u = unique(letters);
  const fresh = u.filter((l) => !tried(l));
  if (!u.length) return "Your name, or any word";
  if (!fresh.length) return "You've met every letter in it. Spell it in one go.";
  return `${u.length} different ${plural(u.length, "hand")}. ${fresh.length} new to you.`;
}

function nameHero() {
  const shown = typed();
  const letters = nameLetters(shown);
  const has = letters.length;
  return shell(
    "home",
    `<div class="name-start" data-fill>
    <form class="ask" data-form="spell" novalidate>
      <h1><label for="name">${started() ? "What shall we spell?" : "What's your name?"}</label></h1>
      <input id="name" name="word" ${import.meta.env.SSR ? "disabled" : ""} value="${esc(shown)}" maxlength="30" autocomplete="off" spellcheck="false" placeholder="Type it" aria-describedby="line fix">
      <p id="line">${nameLine(letters)}</p>
      <p id="fix" role="status">${nameNote(shown)}</p>
      ${started() ? "" : `<p class="first-about">To spell your name in American Sign Language (ASL), sign each letter in order. For Sam, sign S, A, then M. <a href="/alphabet/">See the ASL alphabet chart</a>.</p>`}
    </form>
    <div class="strip" id="strip">${columns(letters)}</div>
    <div class="actions">
      <a class="btn" id="go" href="#/sign/${nameSet(letters)}/0" ${has ? "" : "hidden"}>Sign it with me</a>
      ${started() ? "" : `<a class="btn line" href="#/sign/${nextLesson()}/0">Or start with ${list(D.LESSONS[nextLesson()])}</a>`}
    </div>
    </div>
    <section class="intro">
      <h2>Free ASL fingerspelling practice</h2>
      <p>Type a name to see the handshapes. On a laptop or desktop, sign each letter to your webcam and Knucklephabet tells you what it saw. Your video stays on your device.</p>
      <p>The camera checks 24 letters. You draw J and Z in the air and check them yourself. On a phone you can browse the drawings and send a friend their name. <a href="/about/">What Knucklephabet can and can't do</a></p>
    </section>`,
    "name-page",
  );
}

function alphabet() {
  return `<ol class="abc">${ALL.map((l) => {
    const i = lessonOf(l);
    const word = S.marks[l] === "self" ? "self-checked" : known(l) ? "learned" : tried(l) ? "one pass" : "new";
    return `<li class="${known(l) ? colourOf(l) : ""}" data-s="${known(l) ? "k" : tried(l) ? "t" : "n"}"><a href="#/sign/${i}/${D.LESSONS[i].indexOf(l)}"><b>${U(l)}</b><span>${word}</span></a></li>`;
  }).join("")}</ol>`;
}

/** The end of a name quiz, shown on top of the learner's home. */
export interface Done {
  heading: string;
  motionNote: string;
  letters: string[];
  q: Quiz;
}

/* With "done", this is the page after the name quiz: the moment on top of the learner's home. */
export function back(done?: Done) {
  const i = nextLesson();
  const group = D.LESSONS[i];
  const warm = warmLetters();
  const finished = D.LESSONS.every((g) => [...g].every(tried));
  const words = spellable();
  const onPhone = phone();
  // Warm-ups use the camera, which a phone does not get. There the way on is the next lesson, and the hands to look through.
  const warmUp = !onPhone && warm.length > 0;
  const go = onPhone ? (finished ? "#/course" : `#/sign/${i}/0`) : finished ? "#/warm/review" : warmUp ? `#/warm/${i}` : `#/sign/${i}/0`;
  const moment = done
    ? `<div class="done band"><h1>${done.heading}</h1>${done.motionNote}<div class="strip">${finale(done.letters, true, done.q)}</div><div class="after">${heldNote(done.letters)}</div></div>`
    : "";
  const title = finished ? "You've met every letter" : done ? "Next up" : "Welcome back";
  return shell(
    done ? "" : "home",
    `${moment}<section class="welcome${done ? " sub" : ""}">
      <${done ? "h2" : "h1"}>${title}</${done ? "h2" : "h1"}>
      <p>${
        finished
          ? onPhone
            ? "Look back through the hands whenever you like."
            : "Keep them fresh with a quick warm-up, or spell a word."
          : warmUp
            ? `Warm up with ${warm.length} ${plural(warm.length, "letter")} you know, then learn ${list(group)}.`
            : `Next up: ${list(group)}.`
      }</p>
      <div class="actions flush">
        <a class="btn" href="${go}">${finished ? (onPhone ? "Browse the hands" : "Warm up") : "Continue: " + list(group)}</a>
        ${warmUp && !finished ? `<a class="btn line" href="#/warm/review">Just warm up</a>` : ""}
        ${done ? `<button class="btn line" data-do="restart">Once more</button>` : ""}
      </div>
    </section>
    <section class="where" aria-labelledby="where-h">
      <h2 id="where-h">Where you are</h2>
      <p>${met()} of 24 letters met, ${count()} learned.${words.length ? ` You can spell ${words.length} ${plural(words.length, "word")}.` : ""}</p>
      ${alphabet()}
    </section>
    ${words.length ? `<ul class="words" aria-label="Words you can spell">${words.slice(0, 8).map((w) => `<li><a href="#/spell/${w}">${U(w)}</a></li>`).join("")}</ul>` : ""}
    ${done ? `<div class="done">${reminderBox()}</div>` : ""}
    ${moreCards()}`,
    done ? "back result" : "back",
  );
}

/* Which home this is is settled when Home opens, and kept for as long as it is on screen (screen.ts). */
const settleHome = () => {
  screen.homeFirst ??= !started();
  return true;
};

export const home: Page = {
  prepare: settleHome,
  render: () => (screen.homeFirst ? nameHero() : back()),
};

export const name: Page = { render: nameHero };

/* ---- A friend opens a link with their own name in it ---- */
export const hi: Page = {
  // A link with no letters in it opens the home instead.
  prepare: (raw = "") => nameLetters(fromAddress(raw)).length > 0 || settleHome(),
  render(raw = "") {
    const letters = nameLetters(fromAddress(raw));
    if (!letters.length) return home.render();
    const word = letters.join("");
    return shell(
      "",
      `<div class="ask">
      <h1 class="lead plain">Someone sent you your name in ASL</h1>
      <p class="giant-name">${esc(U(word))}</p>
    </div>
    <div class="strip">${columns(letters, false)}</div>
    <div class="actions"><button class="btn" data-do="adopt" data-arg="${esc(word)}">Sign it with me</button></div>
    <p class="fine">No account to make. Your progress stays on this device.</p>`,
      "invite",
    );
  },
};

export const course: Page = {
  render() {
    const next = nextLesson();
    return shell(
      "course",
      `<h1 class="title">ASL fingerspelling lessons</h1>
    <p class="chart-link">Start with a group or <a href="/alphabet/">look up a single letter in the chart</a>.</p>
    <ol class="wall">${D.LESSONS.map((g, i) => {
      const done = [...g].filter(known).length;
      const note = done === g.length ? "Learned" : i === next ? "Up next" : done ? `${done} of ${g.length}` : "";
      return `<li class="c${(i % 5) + 1}"><a href="#/sign/${i}/0">
        <span class="no">Lesson ${i + 1}</span>${note ? `<span class="note">${note}</span>` : ""}
        <span class="trio">${[...g].map((l) => `<span data-k="${known(l) ? 1 : 0}">${hand(l, "", "")}<b>${U(l)}</b></span>`).join("")}</span></a></li>`;
    }).join("")}</ol>
    <section class="alike" aria-labelledby="alike-h">
      <h2 id="alike-h">Look-alikes, side by side</h2>
      <p>Letters that are easy to mix up. Each page shows them together, with the one thing that sets them apart.</p>
      <ul>${PAIRS.map((c) => `<li><a href="#/compare/${c.letters}/0">${[...c.letters].map(U).join(' <span aria-hidden="true">·</span> ')}</a></li>`).join("")}</ul>
    </section>`,
    );
  },
};

/* The letters that open up the first words, for the empty state: lessons in order until some word can be spelled. */
function firstWordsLetters() {
  const got: string[] = [];
  for (const group of D.LESSONS) {
    got.push(...group);
    if (spellableWords((l) => got.includes(l)).length) break;
  }
  return got;
}

export const me: Page = {
  render() {
    const words = spellable();
    const toLearn = firstWordsLetters().filter((l) => !tried(l));
    return shell(
      "me",
      `<div class="can">
      ${words.length ? `<h1 class="kicker plain">Right now you can spell</h1><ul>${words.slice(0, 14).map((w) => `<li><a href="#/spell/${w}">${U(w)}</a></li>`).join("")}</ul>` : `<p class="kicker">Right now you can spell</p><h1>Nothing yet. Learn ${list(toLearn)} and your first words appear.</h1>`}
    </div>
    <h2 class="vh">Your alphabet</h2>
    ${alphabet()}
    <p class="fine">${count()} of 24 still letters learned. ${storage.ok ? "Saved in this browser only, so clearing browser data erases it." : "This browser is not letting the site save, so what you have learned will be gone when you close this page."} No video leaves your device.</p>
    <div class="actions">${!started() ? `<a class="btn" href="#/sign/0/0">Start with B, L and W</a>` : !phone() && warmLetters().length ? `<a class="btn" href="#/warm/review">Warm up</a>` : D.LESSONS.every((g) => [...g].every(tried)) ? `<a class="btn" href="#/course">Browse the hands</a>` : `<a class="btn" href="#/sign/${nextLesson()}/0">Continue: ${list(D.LESSONS[nextLesson()])}</a>`}</div>
    ${moreCards()}`,
    );
  },
};

/* A word from "You can spell". The address carries the word, so it is read the way the name box reads it. */
export const spell: Page = {
  prepare(w = "") {
    const letters = nameLetters(fromAddress(w));
    return redirectTo(letters.length ? `#/sign/${nameSet(letters)}/0` : "#/");
  },
  render: () => "",
};
