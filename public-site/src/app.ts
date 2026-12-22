/* Puts the site together: the screens, what each button does, the notices around the page, and the moves between screens. */
import { D } from "./data";
import { speller } from "./letters";
import { live, mount, pretend, pretending, REAL, setPaused, turnOff, turnOn } from "./live";
import { nameLetters, nameNote, nameSet } from "./names";
import { checkSaving, learn, lessonOf, replace, RETURNING, S, sync, update, watchOtherTabs } from "./progress";
import { pageForPath, pageTitle as publicTitle } from "./publicPages";
import { paint, setAim, start, startFresh } from "./router";
import { resetScreen, screen } from "./screen";
import { CAMERA_ACTIONS, onReading, pretendControl, waitingOn, watchCamera } from "./screens/camera";
import { chooseName, fit, pick, setLetters } from "./screens/common";
import { watchForms } from "./screens/forms";
import { course, hi, home, me, name, spell } from "./screens/home";
import { letterPractice } from "./screens/letter";
import { compare, lesson } from "./screens/lesson";
import { about, backToReading, openShape, privacy } from "./screens/pages";
import { test, warm } from "./screens/quiz";
import { newQuiz, onward, Q, selfCheck, setQ, sign, T, untarget } from "./step";
import { copy, empty, type Saved } from "./store";
import { byId, hard, phone, phoneQuery, theme, TOOLS, U } from "./view";

const entry = pageForPath(location.pathname);
const PAGES = { [location.pathname]: entry ?? home, home, name, course, sign: lesson, compare, letter: letterPractice, test, warm, me, spell, hi, privacy, about };

/* Each page names itself, for the tab, the history and screen readers. */
function pageTitle(page: string, rest: string[]) {
  const heading = () => document.querySelector("main h1")?.textContent?.replace(/\s+/g, " ").trim();
  const quizzing = (page === "test" || page === "warm") && Q?.order[Q.i] && document.querySelector(".quiz");
  const shown = page === "sign" ? setLetters(rest[0] ?? "0") : [];
  const letter = shown.length ? shown[pick(rest[1] ?? "0", shown.length)] : "";
  const one = U(rest[0] ?? "");
  const names: Record<string, string> = {
    letter: rest[1] === "recall" ? `Sign ${one} without looking` : `Letter ${one}`,
    sign: letter ? `Letter ${U(letter)}` : "Lesson",
    compare: [...(rest[0] || "")].map(U).join(" or ") || "Look-alikes",
    name: "Spell a name",
    course: "All 26 letters",
    me: "What you can spell",
    hi: "Your name in ASL",
    privacy: "Privacy",
    about: "About",
  };
  // Setup, quiz steps and results change in place, so the title follows what is on screen.
  const name = document.querySelector(".setup")
    ? heading()
    : quizzing && Q
      ? `${page === "warm" ? "Warm-up: sign" : "Sign"} ${U(Q.order[Q.i])}, ${Q.i + 1} of ${Q.order.length}`
      : page === "test" || page === "warm"
        ? heading()
        : names[page];
  return name ? `${name} | Knucklephabet` : "Knucklephabet";
}

function after(page: string, rest: string[]) {
  fit();
  if (page !== "privacy" && entry?.path !== "/privacy/") screen.shapeFrom = null;
  document.title = entry && page === location.pathname ? publicTitle(entry) : pageTitle(page, rest);
  // A one-time note counts as seen once it was on screen, which is saved on leaving.
  screen.noteShown ||= !!document.querySelector('[data-once="spacing"]');
  screen.reminderShown ||= !!document.querySelector('[data-once="reminder"]');
  mount(document.querySelector(".live-slot"));
  // A tick later, so releasing or starting the camera never redraws the page in the middle of a redraw.
  // A screen saying "Camera off" never wants the camera, whatever happened before it was drawn.
  queueMicrotask(() => setPaused(!document.querySelector(".live-slot, .cam-state:not(.off)")));
}

/* Test builds only: the Mockup controls, drawn after every screen. */
const controls = () =>
  TOOLS
    ? `<details class="mock"><summary>Mockup controls</summary>
    <button data-do="first">First visit</button>
    <button data-do="return">Returning learner</button>
    <button data-do="theme">Theme: ${S.theme}</button>
    ${pretendControl()}<button data-do="nextday">Pretend it's tomorrow</button><button data-do="phonewarning">Show phone warning</button>
  </details>`
    : "";

addEventListener("hashchange", () => {
  // A one-time note that was on screen has now been seen. Saved only when that is new, so moving never writes for nothing.
  const seenNote = screen.noteShown && !S.spacingSeen;
  const seenOffer = screen.reminderShown && !S.reminderOffered;
  if (seenNote || seenOffer)
    update((s) => {
      if (seenNote) s.spacingSeen = true;
      if (seenOffer) s.reminderOffered = true;
    });
  resetScreen();
  // Moving is a good moment to take in what other tabs saved, and to notice browser data that was cleared.
  if (sync()) theme();
  checkSaving();
  untarget();
  setQ(null);
  paint();
});

/* Another tab's change shows at once only where it cannot interrupt: the theme and the signing hand. */
watchOtherTabs(theme);

/* ---- The popups ---- */
/* The phone warning is a real modal: the page behind it is inert, focus stays inside, and Escape closes it. */
const phoneBar = document.getElementById("phone-notice") as HTMLDialogElement | null;
function showPhoneNotice() {
  if (entry?.path === "/" && phoneBar && !phoneBar.open) phoneBar.showModal();
}
phoneBar?.addEventListener("close", () => {
  // Closed because the device became a laptop is not the learner dismissing it.
  if (phone()) screen.phoneDismissed = true;
  document.getElementById("main")?.focus({ preventScroll: true });
});
if (phone()) showPhoneNotice();

/* The privacy popup, shown until it has been closed once. */
const privacyBox = document.getElementById("privacy-notice") as HTMLDialogElement | null;
const rememberPrivacy = () =>
  update((s) => {
    s.privacySeen = true;
  });
function showPrivacyNotice() {
  if (entry?.path === "/" && !S.privacySeen && privacyBox && !privacyBox.open) privacyBox.showModal();
}
// Escape closes it too, and counts as having seen it.
privacyBox?.addEventListener("close", () => {
  rememberPrivacy();
  document.getElementById("main")?.focus({ preventScroll: true });
});
// One popup at a time: on a phone the laptop warning comes first.
if (phoneBar?.open) phoneBar.addEventListener("close", showPrivacyNotice, { once: true });
else showPrivacyNotice();

addEventListener("resize", fit);
phoneQuery?.addEventListener("change", () => {
  if (phone() && !screen.phoneDismissed) showPhoneNotice();
  // A touch screen that gains a mouse or trackpad can practise now, so the warning no longer applies.
  else if (!phone()) phoneBar?.close();
  paint();
});

/* Coming back from the browser's cache shows the screen as it was left, with a camera that has since been stopped. */
addEventListener("pageshow", (e) => {
  if (e.persisted) paint();
});

/* ---- Test-build controls ---- */
const dayBefore = (day: string) => {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d - 1).toLocaleDateString("en-CA");
};

/** A fresh start with these fields, as a new learner. The signing hand and theme stay as they are, and what this tab
 *  holds about the last learner goes with their progress. */
function reset(fields: Partial<Saved>) {
  screen.camOff = false;
  screen.nameDraft = null;
  resetScreen();
  turnOff();
  replace({ ...empty(), theme: S.theme, ...(S.left ? { left: true } : {}), ...fields });
  setQ(null);
  untarget();
  startFresh();
  if (location.hash === "#/") paint();
  else location.hash = "#/";
}

/* ---- What each button does, by its data-do. It gets the button's data-arg, and the button. ---- */
type Action = (arg: string | undefined, el: HTMLElement) => void;
const ACTIONS: Record<string, Action> = {
  ...CAMERA_ACTIONS,
  sign,
  self: selfCheck,
  next: () => onward(false),
  skip: () => onward(true),
  peek: () => {
    T.peek = true;
    paint();
  },
  /* A letter drawn in the air, in a quiz: the learner marks it. */
  drew: () => {
    if (!T.letter || T.state === "passed") return;
    learn(T.letter, "self");
    if (Q) Q.how[Q.i] = "self";
    T.by = "self";
    T.state = "passed";
    paint();
  },
  /* A letter drawn in the air, in a lesson. */
  motion: (l) => {
    if (l) learn(l, "self");
    paint();
  },
  begin: () => {
    if (Q) Q.begun = true;
    paint();
    // Safari does not focus a button when it is clicked, so the focus is placed on the first letter explicitly.
    const letter = document.querySelector<HTMLElement>(".quiz > h1");
    if (letter) {
      letter.tabIndex = -1;
      letter.focus({ preventScroll: true });
    }
  },
  restart: () => {
    screen.heldNow.clear();
    screen.reminderWhen = null;
    // A new quiz: nothing shown or missed in the last one carries into it. It asks the same letters in the same order,
    // even in a warm-up, whose choice of letters moves on once they have been practised.
    setQ(Q ? newQuiz(Q.key, Q.order) : null);
    untarget();
    paint();
  },
  "spacing-ok": () => {
    update((s) => {
      s.spacingSeen = true;
    });
    screen.noteShown = false;
    setAim(".done .actions .btn");
    paint();
  },
  "setup-done": () => {
    update((s) => {
      s.setup = true;
    });
    paint();
  },
  adopt: (raw = "") => {
    chooseName(raw.replace(/^./, (c) => c.toUpperCase()));
    screen.nameDraft = null;
    location.hash = `#/sign/${nameSet(nameLetters(raw))}/0`;
  },
  "shape-open": (_, button) => openShape(button),
  "shape-back": backToReading,
  "privacy-ok": () => {
    // Saved here as well as on close, because "Read the details" leaves the page straight away.
    rememberPrivacy();
    privacyBox?.close();
  },
  "phone-ok": () => phoneBar?.close(),
  // Changing hands redraws nothing: what the learner typed, opened or was told on this screen stays as it was.
  handed: () => {
    update((s) => {
      s.left = !S.left;
      s.at = { ...s.at, left: Date.now() };
    });
    theme();
  },
  theme: () => {
    update((s) => {
      s.theme = ({ system: "light", light: "dark", dark: "system" } as const)[S.theme];
      s.at = { ...s.at, theme: Date.now() };
    });
    theme();
    paint();
  },
  first: () => reset({ marks: {}, name: "" }),
  return: () => reset({ marks: { ...RETURNING }, name: "Sam", setup: true, reminderOffered: true }),
  nextday: () => {
    // Every first pass moves a day back, as if it were made yesterday. Moving it back never loses to another tab's copy.
    update((s) => {
      s.days = Object.fromEntries(Object.entries(s.days ?? {}).map(([l, d]) => [l, dayBefore(d)]));
    });
    paint();
  },
  phonewarning: showPhoneNotice,
};

document.addEventListener("click", (e) => {
  if (!(e.target instanceof Element)) return;
  // The second click of a double-click lands on whatever the first one just put under the pointer, so it is never meant.
  if (e.detail > 1 && e.target.closest("a[href], button, summary")) {
    e.preventDefault();
    e.stopImmediatePropagation();
    return;
  }
  if (e.target.closest(".skip")) {
    e.preventDefault();
    byId("main").focus();
    return;
  }
  const el = e.target.closest<HTMLElement>("[data-do]");
  const action = el?.dataset.do;
  if (el && action) ACTIONS[action]?.(el.dataset.arg, el);
});

/* Holding a key down repeats it. A held Enter would press each button that appears under the focus in turn, marking a
   whole quiz or skipping a "press again" check, so only the first press of a held key counts. */
document.addEventListener(
  "keydown",
  (e) => {
    if (e.repeat && e.key === "Enter") e.preventDefault();
  },
  true,
);

watchForms();
watchCamera();

/* Only the "friends" build, the private copy friends test, greets them. The public site never loads that code. */
if (import.meta.env.MODE === "friends") void import("./friends");

theme();
start(PAGES, after, controls);

/* Test builds only: put the page's internals on window, so the rig can set up screens the way it always has. */
if (import.meta.env.MODE === "test") {
  const view = {
    D, S, T, ACTIONS, paint, live, turnOn, turnOff, onReading, onward, lessonOf, hard, nameNote, speller, phone, theme,
    heldNow: screen.heldNow,
    // The rig sets S by hand and then saves, meaning "this is the learner now", as a fresh page load would read it.
    save: () => {
      replace(copy(S));
      screen.camOff = !!S.nocam;
      screen.homeFirst = null;
      screen.noteShown = false;
      screen.reminderShown = false;
    },
    get camOff() {
      return screen.camOff;
    },
    set camOff(v: boolean) {
      screen.camOff = v;
    },
    get Q() {
      return Q;
    },
    set Q(q) {
      setQ(q);
    },
    // The rig's names for the pretend camera: CAM is what it shows, camStarted whether it is on.
    get CAM() {
      return pretending();
    },
    set CAM(v) {
      pretend(v);
    },
    get wrong() {
      return waitingOn();
    },
    get camStarted() {
      return live.state !== "off";
    },
    set camStarted(v: boolean) {
      if (!REAL) {
        if (v) turnOn();
        else turnOff();
      }
    },
  };
  Object.defineProperties(window, Object.getOwnPropertyDescriptors(view));
}
