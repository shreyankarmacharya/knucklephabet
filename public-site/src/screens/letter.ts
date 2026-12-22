/* One letter on its own, for someone who came to learn just that one: signed while looking at the drawing, or from
   memory. Nothing here leads on to another letter. It runs in place on the letter's own guide page too. */
import { D } from "../data";
import { ALL } from "../letters";
import { redirectTo, type Page } from "../router";
import { screen } from "../screen";
import { Q, quiz, studyKey, T, target } from "../step";
import { colourOf, describe, hand, hard, phone, rivalOf, U } from "../view";
import { needsSetup, shell } from "./common";
import { learnLine, letterPath } from "./guides";
import { palm, setupPage, youHtml } from "./lesson";
import { card } from "./quiz";

const lookHash = (l: string) => `#/letter/${l}`;
const recallHash = (l: string) => `#/letter/${l}/recall`;

const crumb = (l: string) => `<nav class="crumb" aria-label="Breadcrumb"><a href="${letterPath(l)}">Back to the letter ${U(l)} guide</a></nav>`;

/* The two ways to go again, the same and in the same order in both views. The one for the view on screen starts afresh
   in place, and the other is a link to the other view. */
const retryWithout = (l: string, here: boolean) =>
  here
    ? `<button class="btn" data-do="restart" data-k="next">Retry without looking</button>`
    : `<a class="btn" href="${recallHash(l)}" data-k="next">Retry without looking</a>`;

/* A phone has no view without the drawing, so there this is the only choice, and the main one. */
const retryAfter = (l: string, here: boolean) =>
  here
    ? `<button class="btn${phone() ? `" data-k="next` : " line"}" data-do="again">Retry after looking</button>`
    : `<a class="btn line" href="${lookHash(l)}">Retry after looking</a>`;

function movingBox(l: string) {
  return T.state === "passed"
    ? `<p>You marked ${U(l)} yourself. The camera can't check a moving letter.</p>`
    : `<p>A moving letter. The camera can't check it, so you do.</p><button class="btn" data-do="self" data-k="next">I drew it</button>`;
}

function look(l: string) {
  const moving = !!D.MOTION[l];
  const checking = !phone() && !moving;
  const passed = T.state === "passed";
  const rival = rivalOf(l);
  const ways = passed
    ? (phone() ? "" : retryWithout(l, false)) + retryAfter(l, true)
    : phone()
      ? ""
      : `<a class="btn line" href="${recallHash(l)}">Try without looking</a>`;
  return shell(
    "",
    `${crumb(l)}
    <div class="stage">
      <div class="ref ${colourOf(l)}">
        <h1 class="giant">Letter ${U(l)}</h1>
        ${hand(l, "big")}
        <div class="say">
          <p class="desc">${describe(l)}</p>
          ${palm(l) ? `<p>${palm(l)}</p>` : ""}
          ${D.TIPS[l] ? `<p>${D.TIPS[l]}</p>` : ""}
          ${rival ? `<p class="mixed">Looks a bit like ${U(rival)}. ${D.MISREADS[l][rival]}</p>` : ""}
          ${checking && hard(l) && !screen.camOff && !passed ? `<p class="mixed">The camera often struggles with ${U(l)}, so you are the judge. If your hand matches the drawing, mark it yourself.</p>` : ""}
        </div>
      </div>
      <div class="you">${youHtml({ l, passed, checking, moving: moving ? movingBox(l) : "", ways: ways + learnLine() })}</div>
    </div>`,
    "lesson",
    true,
  );
}

export const letterPractice: Page = {
  prepare(l = "", view, extra) {
    if (!ALL.includes(l)) return redirectTo("#/course");
    if (view !== undefined && (view !== "recall" || extra !== undefined || phone())) return redirectTo(lookHash(l));
    if (needsSetup()) return true;
    // A letter drawn in the air is targeted too, so "I drew it" has a letter to mark.
    if (view) quiz("letter:" + l, [l], true);
    else target(l, "study", studyKey());
    return true;
  },
  render(l = "", view) {
    if (needsSetup()) return setupPage();
    if (!view) return look(l);
    if (!Q) return "";
    const alone = { top: crumb(l), done: retryWithout(l, true) + retryAfter(l, false), lookHref: lookHash(l), foot: learnLine() };
    return shell("", card(Q, { alone }), "quiz-page", true);
  },
};
