/* Quizzes: the drawing is hidden. A name is asked in order, so the learner really spells it. Warm-ups are quizzes on
   letters the learner already knows. */
import { D } from "../data";
import { unique } from "../letters";
import { collapse, isDouble, isNameSet, slots } from "../names";
import { nextLesson, tried } from "../progress";
import { redirectTo, type Page } from "../router";
import { screen } from "../screen";
import { Q, quiz, T, type Quiz } from "../step";
import { colourOf, describe, hand, hard, list, phone, rivalOf, U } from "../view";
import { unlockedBy } from "../words";
import { cam, camOffBox, hintHtml, unavailable } from "./camera";
import { isLesson, isMine, nameAddressRight, nameColour, nameOf, needsSetup, PAIRS, pairLink, setLetters, shell, warmLetters } from "./common";
import { back } from "./home";
import { palm, setupPage } from "./lesson";
import { finale, gain, heldNote, reminderBox, shareBox } from "./results";

interface CardFor {
  /** The name being spelled, for a name quiz. */
  word?: string[] | null;
  /** The warm-up's lesson number, or "review", for a warm-up. */
  warm?: string;
  /** A single letter with no queue behind it (screens/letter.ts). Each part stands in for the queue's own: `top` for
   *  the place in the quiz, `done` for Next, and a link to `lookHref` for Skip. */
  alone?: { top: string; done: string; lookHref: string; foot: string };
}

export function card(q: Quiz, ctx: CardFor) {
  const l = q.order[q.i];
  const n = q.order.length;
  const r = rivalOf(l);
  const noCam = screen.camOff;
  const moving = !!D.MOTION[l];
  const stuck = T.state === "stuck";
  const compareOn = !moving && T.state !== "passed" && (stuck || T.peek);
  const c = ctx.word ? nameColour(l, ctx.word) : colourOf(l);
  const sl = ctx.word ? slots(ctx.word) : [];
  const doubled = ctx.word && isDouble(ctx.word, q.i);
  const selfMarked = T.state === "passed" && T.by === "self";
  const skip = (label: string) =>
    ctx.alone ? `<a class="btn line" href="${ctx.alone.lookHref}">${label}</a>` : `<button class="btn line" data-do="skip">Skip</button>`;
  const progress = ctx.alone
    ? ctx.alone.top
    : ctx.word
    ? `<ol class="spelled" style="--n:${ctx.word.length}" aria-label="Spelling ${U(ctx.word.join(""))}, letter ${q.i + 1} of ${n}">${ctx.word
        .map((x, i) => `<li data-s="${sl[i] < q.i ? "done" : sl[i] === q.i ? "now" : "later"}">${sl[i] < q.i && q.how[sl[i]] !== "skip" ? U(x) : `&nbsp;<span class="vh">${sl[i] < q.i ? "skipped" : sl[i] === q.i ? "this letter" : "to come"}</span>`}</li>`)
        .join("")}</ol>`
    : `<p class="count">${ctx.warm ? "Warm-up. " : ""}${q.i + 1} of ${n}</p>`;
  const last = q.i + 1 >= n;
  const nextLabel = last ? (ctx.warm && ctx.warm !== "review" ? "Start " + list(D.LESSONS[Number(ctx.warm)]) : "Finish") : "Next letter";
  const peekLabel = noCam ? "Show me the drawing" : "I'm holding it, let me compare";
  const body = compareOn
    ? `<div class="stuck">
        <h1>${stuck ? "Have a look" : "Compare your " + U(l)}</h1>
        <div class="two">
          ${noCam ? "" : cam()}
          <figure>${hand(l, "big")}<figcaption><b>${U(l)}</b>${describe(l)}<span class="palm">${palm(l)}</span></figcaption></figure>
          ${r ? `<figure>${hand(r, "big")}<figcaption><b>${U(r)}</b>${describe(r)}<span class="palm">${palm(r)}</span></figcaption></figure>` : ""}
        </div>
        ${r ? `<p>${D.MISREADS[l][r]}</p>` : ""}
        <p>${hard(l) && !noCam ? `The camera often struggles with ${U(l)}, so you are the judge. ` : ""}If your hand matches the ${U(l)} drawing, count it.</p>
        <div class="actions"><button class="btn" data-do="self">Mine matches</button><button class="btn line" data-do="again">Try again</button>${skip("Retry after looking")}</div>
      </div>`
    : `<h1><span class="ask-small">Sign the letter </span>${U(l)}</h1>
      ${
        moving
          ? `<div class="moving"><p>${selfMarked ? `You marked ${U(l)} yourself.` : `${U(l)} is drawn in the air. The camera can't check it, so you do.`}</p>${doubled && !selfMarked ? `<p>Double ${U(l)}: small bounce or slide.</p>` : ""}</div>`
          : `<p class="hush">${T.state === "passed" ? "" : doubled ? `Double ${U(l)}: small bounce or slide.${noCam ? "" : " The camera counts it once."}` : "No drawing this time."}</p>${noCam ? camOffBox(true) : cam()}`
      }
      ${T.missed && T.state !== "passed" && !noCam && !unavailable() ? hintHtml(l) : ""}
      <div class="actions">${
        T.state === "passed"
          ? (ctx.alone?.done ?? `<button class="btn" data-do="next" data-k="next">${nextLabel}</button>`)
          : moving
            ? `<button class="btn" data-do="drew" data-k="next">I drew it</button>${skip("Look at " + U(l))}`
            : `${T.state === "missed" ? `<button class="btn" data-do="again">Try again</button>` : ""}${hard(l) || noCam ? `<button class="btn line" data-do="peek">${peekLabel}</button>` : ""}${skip("Look at " + U(l))}`
      }</div>`;
  // A new place, or the drawing shown or hidden again, is a new view, and starts at its heading.
  return `<div class="quiz ${c}${ctx.alone ? " alone" : ""}" data-state="${T.state}" data-view="q${q.id}:${q.i}:${compareOn ? "compare" : "ask"}" data-fill>
    <i class="flood" aria-hidden="true"></i>
    ${progress}
    ${body}
    ${ctx.alone?.foot ?? ""}
  </div>`;
}

function notice() {
  return shell(
    "",
    `<div class="done">
      <h1>Practice needs a laptop</h1>
      <p class="lead">The camera check works on a laptop or desktop with a webcam. You can still look through the hands here, and send a friend their name.</p>
      <div class="actions"><a class="btn" href="#/course">Back to the hands</a></div>
      ${shareBox("friend-phone")}
    </div>`,
  );
}

function result(set: string, q: Quiz, pool: string[]) {
  const isName = isNameSet(set);
  const letters = isName ? nameOf(set) : set === "warm" ? q.order : pool;
  const word = U(letters.join(""));
  const skipped = q.skipped;
  const i = nextLesson();
  // -1 once every lesson is done, and then there is no next lesson to offer.
  const group = i < 0 ? "" : D.LESSONS[i];
  const words = group ? unlockedBy(group, tried) : [];
  const alike = !isName && set !== "warm" ? PAIRS.filter((c) => c.after === Number(set) + 1) : [];
  const drawn = unique(letters.filter((l) => D.MOTION[l] && q.order.some((x, k) => x === l && q.how[k] !== "skip")));
  const motionNote = isName && drawn.length ? `<p class="lead">${list(drawn.join(""))} ${drawn.length > 1 ? "are" : "is"} drawn in the air, so you marked ${drawn.length > 1 ? "them" : "it"} yourself.</p>` : "";
  const heading =
    set === "warm"
      ? "Warm-up done"
      : skipped.length
        ? `${q.order.every((_, k) => q.how[k] === "skip") ? "" : isName ? "Nearly. " : "Good run. "}${list(unique(skipped))} can wait.`
        : isName
          ? `You just spelled ${word}`
          : `You passed ${list(letters)}`;
  const next = i < 0 ? `<a class="btn" href="#/">Back home</a>` : `<a class="btn" href="#/sign/${i}/0">${isName || set === "warm" ? "Learn " + list(group) : "Lesson " + (i + 1) + ": " + list(group)}</a>`;
  // After the name quiz the learner lands on their home, with the moment on top.
  if (isName) return back({ heading, motionNote, letters, q });
  return shell(
    "",
    `<div class="done">
      <h1>${heading}</h1>
      ${motionNote}
      <div class="strip">${finale(letters, isName, q)}</div>
      <div class="after">
        ${heldNote(letters)}
        ${gain()}
        ${words.length ? `<p class="gain">Learn ${list(group)} and you can also spell ${list(words)}.</p>` : ""}
        ${alike.length ? `<p class="gain">Easy to mix up: ${alike.map(pairLink).join(" ")}</p>` : ""}
      </div>
      <div class="actions flush">${next}<button class="btn line" data-do="restart">Once more</button>${isName ? `<a class="btn line" href="#/name">Spell another name</a>` : ""}</div>
      ${reminderBox()}
      ${shareBox("friend-done")}
    </div>`,
    "result",
  );
}

/* The quiz opens on its own screen, so nothing is read from the camera until the learner presses Start. */
function quizIntro(pool: string[], word: string[] | null) {
  // Letters drawn in the air are never checked by the camera, so the promise names them.
  const drawn = unique(pool.filter((l) => D.MOTION[l]));
  const them = drawn.length > 1 ? "them" : "it";
  const how =
    drawn.length === pool.length
      ? `${list(drawn)} ${drawn.length > 1 ? "are" : "is"} drawn in the air, so you mark ${them} yourself.`
      : screen.camOff
        ? "Then check yourself against the drawing."
        : drawn.length
          ? `The camera checks each one except ${list(drawn)}, which you mark yourself.`
          : "The camera checks each one.";
  return shell(
    "",
    `<div class="setup" data-view="intro">
      <h1>Now without looking</h1>
      <p class="lead">${word ? `Spell ${isMine(word) ? "your name" : U(word.join(""))} from memory, one letter at a time.` : `Sign ${list(pool)} from memory, one at a time.`} The drawing is hidden. ${how}</p>
      <div class="actions flush"><button class="btn" data-do="begin" data-k="next">Start</button></div>
    </div>`,
    "setup-page",
  );
}

/* A lesson's quiz asks its still letters; a lesson of letters drawn in the air has nothing to quiz. */
const testPool = (set: string) => (isNameSet(set) ? collapse(nameOf(set)) : setLetters(set).filter((l) => !D.MOTION[l]));

/** The quiz after a lesson or a name. */
export const test: Page = {
  prepare(set = "0") {
    if (!nameAddressRight("test", set)) return false;
    if (!isNameSet(set) && !isLesson(set)) return redirectTo("#/course");
    if (phone() || needsSetup()) return true;
    const pool = testPool(set);
    // A lesson of letters drawn in the air ends with Done, back to the hands.
    if (!pool.length) return redirectTo("#/course");
    quiz("test" + set, pool, isNameSet(set));
    return true;
  },
  render(set = "0") {
    if (phone()) return notice();
    if (needsSetup()) return setupPage();
    const q = Q;
    if (!q) return "";
    const pool = testPool(set);
    const word = isNameSet(set) ? nameOf(set) : null;
    if (!q.order[q.i]) return result(set, q, pool);
    if (!q.begun && q.i === 0) return quizIntro(pool, word);
    return shell("", card(q, { word }), "quiz-page", true);
  },
};

/** A warm-up on letters already met, before a lesson ("#/warm/3") or on its own ("#/warm/review"). */
export const warm: Page = {
  prepare(arg = "review") {
    if (arg !== "review" && !isLesson(arg)) return redirectTo("#/warm/review");
    if (phone() || needsSetup()) return true;
    const pool = warmLetters();
    if (!pool.length) return redirectTo(arg === "review" ? "#/" : `#/sign/${arg}/0`);
    // Asked in the order chosen, so a letter waiting for its second pass comes first.
    const q = quiz("warm" + arg, pool, true);
    // A warm-up before a lesson goes straight on to the lesson.
    if (!q.order[q.i] && arg !== "review") return redirectTo(`#/sign/${arg}/0`);
    return true;
  },
  render(arg = "review") {
    if (phone()) return notice();
    if (needsSetup()) return setupPage();
    const q = Q;
    if (!q) return "";
    if (!q.order[q.i]) return result("warm", q, warmLetters());
    return shell("", card(q, { warm: arg }), "quiz-page", true);
  },
};
