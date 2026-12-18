/* Drawing the screen for the address, and where focus and scrolling go when it is drawn again. */
import { byId } from "./view";

/** A screen. `prepare` points the checking and the quiz at what the address names, and may redirect: it returns false
 *  then, and nothing is drawn. `render` only builds the HTML. Both run on every redraw, so prepare must be idempotent. */
export interface Page {
  prepare?: (...args: string[]) => boolean;
  render: (...args: string[]) => string;
}

/** Runs after each redraw with the page drawn and its address parts. */
type After = (page: string, rest: string[]) => void;

let pages: Record<string, Page> = {};
let afterPaint: After = () => {};
/** Drawn after every screen, for the test builds' controls. */
let tail = () => "";
let last = "";
/* Where focus goes when a redraw removes the focused control. An action can name a spot; otherwise the screen's heading. */
let aim = "";
export const setAim = (selector: string) => {
  aim = selector;
};
const FOCUSABLE = "a[href], button, input, select, textarea, summary, [tabindex]";
const route = () => location.hash.startsWith("#/") ? location.hash.slice(2).split("/").filter(Boolean) : [location.pathname];

/** Puts an address typed by hand right, instead of showing something else under it. For a page's prepare. */
export function redirectTo(hash: string): false {
  location.replace(hash);
  return false;
}

/* A redraw rebuilds every field. What the learner typed, which sections they opened, and what a form told them
   (a link to copy by hand, "press again to go on") are kept for as long as the address and the view stay the same, even
   across a screen that stands in for a while, such as the laptop notice when a touch screen takes over. */
const formKey = (form: Element) => `${form.getAttribute("data-form") ?? ""}:${form.querySelector("input")?.id ?? ""}`;
const fieldKey = (el: HTMLInputElement) => {
  const form = el.closest("[data-form]");
  return el.id || `${form ? formKey(form) : ""}:${el.name}`;
};
const summaryOf = (d: HTMLDetailsElement) => d.querySelector("summary")?.textContent ?? "";
const drafts = { values: new Map<string, string>(), open: new Map<string, boolean>(), status: new Map<string, string>(), confirm: new Map<string, string>() };

function takeDrafts(app: HTMLElement) {
  app.querySelectorAll("input").forEach((el) => {
    // A day or time half typed has no value yet. Keeping that empty value would blank the whole field, so the last whole one stays.
    if (el.validity.badInput) return;
    if (el.value !== el.defaultValue) drafts.values.set(fieldKey(el), el.value);
    else drafts.values.delete(fieldKey(el));
  });
  // Keyed by the summary, not the position: when one section disappears, the next must not inherit its state.
  app.querySelectorAll("details").forEach((d) => drafts.open.set(summaryOf(d), d.open));
  app.querySelectorAll<HTMLElement>("[data-form]").forEach((form) => {
    const key = formKey(form);
    const status = form.querySelector(".status");
    if (status) drafts.status.set(key, status.textContent ?? "");
    if (form.dataset.confirm !== undefined) drafts.confirm.set(key, form.dataset.confirm);
    else drafts.confirm.delete(key);
  });
}
function putDrafts(app: HTMLElement) {
  app.querySelectorAll("input").forEach((el) => {
    const value = drafts.values.get(fieldKey(el));
    if (value !== undefined) el.value = value;
  });
  app.querySelectorAll("details").forEach((d) => {
    const was = drafts.open.get(summaryOf(d));
    if (was !== undefined) d.open = was;
  });
  app.querySelectorAll<HTMLElement>("[data-form]").forEach((form) => {
    const key = formKey(form);
    const status = form.querySelector(".status");
    const said = drafts.status.get(key);
    if (status && said) status.textContent = said;
    const confirm = drafts.confirm.get(key);
    if (confirm !== undefined) form.dataset.confirm = confirm;
  });
}
function forgetDrafts() {
  for (const map of Object.values(drafts)) map.clear();
}

/* Set by a reset, so the next screen starts empty instead of inheriting the last learner's typing. */
let fresh = false;
export const startFresh = () => {
  fresh = true;
};

/* A screen can change what it shows without changing address: a quiz moves to its next place, a drawing is shown, setup
   moves on a step. Those parts say what they are in data-view, and a new one is a new view, which starts at its heading. */
const viewOf = (app: HTMLElement) => app.querySelector<HTMLElement>("[data-view]")?.dataset.view ?? "";

/* A new view starts at the top of the page. When it does not fit in the window, it starts at its heading instead, so
   what it asks is on screen rather than above it. */
function startAtTop(app: HTMLElement) {
  scrollTo(0, 0);
  const view = app.querySelector<HTMLElement>("[data-view]");
  const heading = (view ?? app).querySelector<HTMLElement>("h1");
  const box = view ?? heading;
  if (heading && box && box.getBoundingClientRect().bottom > innerHeight + 1) heading.scrollIntoView({ block: "start" });
}

/* What a focused control is, so the same control drawn again can be told from a new one. */
const placeOf = (el: Element | null) => (el instanceof HTMLElement ? el.dataset.k || el.id || (el.matches("main h1") ? "heading" : "") : "");

export function paint() {
  const [page = "home", ...rest] = route();
  const app = byId("app");
  const hash = location.hash;
  const moved = last !== hash;
  const active = document.activeElement;
  const had = app.contains(active);
  const focus = active instanceof HTMLElement ? active.dataset.k : undefined;
  const typingId = active instanceof HTMLInputElement && had ? active.id : "";
  const cursor = active instanceof HTMLInputElement ? [active.selectionStart, active.selectionEnd] : [];
  if (moved || fresh) forgetDrafts();
  else takeDrafts(app);
  fresh = false;
  const view = moved ? "" : viewOf(app);
  const y = scrollY;
  const screen = Object.hasOwn(pages, page) ? pages[page] : pages.home;
  let html: string;
  try {
    // A screen that redirects draws nothing: the move it makes draws the next one.
    html = (!screen.prepare || screen.prepare(...rest) ? screen.render(...rest) : "") + tail();
  } catch (error) {
    // A mistyped address must not leave a half-drawn page with no way out.
    console.error(error);
    if (page === "home") throw error;
    location.replace("#/");
    return;
  }
  app.innerHTML = html;
  const newView = !moved && viewOf(app) !== view;
  // A new view starts clean, so a result reached again through "Once more" never shows what was typed on the last one.
  if (newView) forgetDrafts();
  else putDrafts(app);
  app.classList.toggle("still", !moved);
  // The hash drawn for, not the one now: a screen that redirects while drawing must leave the next paint a real move.
  last = hash;
  afterPaint(page, rest);
  if (moved || newView) startAtTop(app);
  else scrollTo(0, y);
  const main = document.getElementById("main");
  // A new view is a new question, so focus never stays on a button that only shares a name with the last one: the next
  // letter's "I drew it" is not the "Next letter" just pressed, and a second press must not answer what was never seen.
  const kept = focus && !newView ? app.querySelector<HTMLElement>(`[data-k="${focus}"]`) : null;
  const typing = typingId && !newView ? app.querySelector<HTMLInputElement>(`#${CSS.escape(typingId)}`) : null;
  let spot: HTMLElement | null = null;
  if (moved) spot = main;
  else if (kept) spot = kept;
  else if (typing) spot = typing;
  else if (had) spot = active?.id === "main" ? main : ((aim ? app.querySelector<HTMLElement>(aim) : null) ?? app.querySelector<HTMLElement>("main h1") ?? main);
  aim = "";
  if (spot) {
    if (!spot.matches(FOCUSABLE)) spot.tabIndex = -1;
    spot.focus({ preventScroll: true });
    if (spot === typing && typing && cursor[0] != null && cursor[1] != null) typing.setSelectionRange(cursor[0], cursor[1]);
    // When focus goes somewhere new, in a short window that can be below the fold, or a heading above it, so it is brought
    // into sight, moving the page no further than needed. A redraw that keeps focus where it was, as the camera's many
    // redraws do, never moves the page away from where the learner scrolled.
    const before = had ? placeOf(active) : "";
    const box = spot.getBoundingClientRect();
    if (spot !== main && (!before || placeOf(spot) !== before) && (box.top < 0 || box.bottom > innerHeight)) spot.scrollIntoView({ block: "nearest" });
  }
}

/** Sets the screens, what runs after each redraw, and what is drawn after every screen, then draws the first one. */
export function start(screens: Record<string, Page>, after: After, drawAfter: () => string) {
  pages = screens;
  afterPaint = after;
  tail = drawAfter;
  paint();
}
