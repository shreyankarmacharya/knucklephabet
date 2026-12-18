/* What the screens remember that is not saved progress. Part of it belongs to the screen on show and starts over with
   every move between screens (resetScreen); the rest belongs to this tab. */
import { S } from "./progress";

interface ReminderWhen {
  day: string;
  time: string;
  last: string;
}

export const screen = {
  /* ---- This screen only ---- */
  /** Where first-run setup is: 0 the explanation, 1 "Hold up your hand". */
  setupStep: 0,
  /** Setup has seen the learner's hand. */
  handSeen: false,
  /** The one-time spacing note was on screen, so leaving counts as having seen it. */
  noteShown: false,
  /** The reminder was offered on screen, so leaving counts as the offer made. */
  reminderShown: false,
  /** The reminder's suggested day and time, fixed when it first shows. Worked out again on every redraw, they would move
   *  to the day after when the page stays open past midnight, and take the learner's choice with them. */
  reminderWhen: null as ReminderWhen | null,
  /** Which home this is, the name box of a first visit or the way back in, settled when Home opens. Progress made in
   *  another tab, or in this one, never swaps the name box away while someone is typing in it. */
  homeFirst: null as boolean | null,
  /** Letters passed again today, which count as learned only on another day. */
  heldNow: new Set<string>(),

  /* ---- This tab ---- */
  /** What is typed in the name box before it is sent. Only sending it, or "Sign it with me", makes it the name, so going
   *  Back never changes an earlier quiz. */
  nameDraft: null as string | null,
  /** Whether the learner turned the camera off in this tab. Each tab has its own camera, so another tab turning its
   *  camera off or on never changes this one: the screen and the camera always agree. The saved choice only sets how a
   *  new visit starts. */
  camOff: !!S.nocam,
  /** The phone warning was closed. Not saved: it comes back on every visit from a phone. */
  phoneDismissed: false,
  /** Privacy page: how far down the window the "shape of your hand" phrase was when the box opened. */
  shapeFrom: null as number | null,
};

/** Starts the screen's own state over, for a new screen. */
export function resetScreen() {
  screen.setupStep = 0;
  screen.handSeen = false;
  screen.noteShown = false;
  screen.reminderShown = false;
  screen.reminderWhen = null;
  screen.homeFirst = null;
  screen.heldNow.clear();
}
