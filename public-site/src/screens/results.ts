/* What ends a quiz: the letters and how each went, the note about spacing, the calendar reminder and sharing a name. */
import { D } from "../data";
import { unique } from "../letters";
import { slots } from "../names";
import { lastDay, pad2, reminderFile, timeExists } from "../reminder";
import { met, S, update } from "../progress";
import { screen } from "../screen";
import type { Quiz } from "../step";
import { colourOf, hand, list, U } from "../view";
import { nameColour, warmLetters } from "./common";

/** The quiz's letters as tiles, each saying how its place ended. A name can hold the same letter twice, and the two
 *  places can end differently. */
export function finale(letters: string[], byName: boolean, q: Quiz) {
  const place = byName ? slots(letters) : null;
  return letters
    .map((l, i) => {
      const how = q.how[place ? place[i] : q.order.indexOf(l)];
      const note = how === "skip" ? "Skipped" : how === "self" || (how === undefined && (D.MOTION[l] || S.marks[l] === "self")) ? "Marked by you" : "Passed";
      return `<div class="col ${byName ? nameColour(l, letters) : colourOf(l)}"><b>${U(l)}</b>${hand(l, "", "Handshape for " + U(l))}<span>${note}</span></div>`;
    })
    .join("");
}

/* ---- Spacing: a second pass only makes a letter "learned" on a later day. Passing twice in one sitting feels like
   learning but sticks less. The first time, a note says so; the app marks it seen once it was on screen. ---- */
export function heldNote(letters: string[]) {
  // Only letters still waiting: one passed again since, or marked by the learner, already counts.
  const held = unique(letters).filter((l) => screen.heldNow.has(l) && S.marks[l] === "once");
  if (!held.length) return "";
  if (S.spacingSeen) return `<p class="gain">${list(held)} will count as learned when you pass ${held.length > 1 ? "them" : "it"} on another day.</p>`;
  return `<div class="note" role="note" data-once="spacing">
    <p><b>${list(held)} will count as learned on another day.</b> Practice spread over days sticks far better than repeats in one sitting, so the warm-up next time finishes the job.</p>
    <button class="btn line" data-do="spacing-ok">Got it</button>
  </div>`;
}

export const gain = () =>
  `<p class="gain">You've met <b>${met()} of 24</b> letters. A letter counts as learned after a second pass on another day, and the warm-up next time gives you that.</p>`;

/* ---- A reminder the learner chooses: one calendar event, made in the browser. Nothing is sent anywhere. ---- */
export function reminderBox() {
  // The reminder is for a warm-up, so it is only offered once there is something to warm up.
  if (S.reminderOffered || S.reminded || !warmLetters().length) return "";
  if (!screen.reminderWhen) {
    const t = new Date();
    // Tomorrow at this time. If the clocks go forward over that time tomorrow, the date moves it to the time it becomes,
    // so the suggestion always exists.
    const at = new Date(t.getFullYear(), t.getMonth(), t.getDate() + 1, t.getHours(), t.getMinutes());
    screen.reminderWhen = { day: at.toLocaleDateString("en-CA"), time: `${pad2(at.getHours())}:${pad2(at.getMinutes())}`, last: lastDay(t).toLocaleDateString("en-CA") };
  }
  const { day, time, last } = screen.reminderWhen;
  return `<details class="remind" data-once="reminder"><summary>Add a reminder to your calendar</summary>
    <form data-form="remind">
      <p>Pick a day and time. You get a small calendar file to open, and your calendar does the reminding.</p>
      <div class="when">
        <label>Day <input type="date" id="remind-day" name="day" value="${day}" min="${day}" max="${last}" required></label>
        <label>Time <input type="time" id="remind-time" name="time" value="${time}" required></label>
        <button class="btn line" type="submit">Download reminder</button>
      </div>
      <p class="status" role="status"></p>
    </form>
  </details>`;
}

export function makeReminder(form: HTMLFormElement) {
  const status = form.querySelector(".status");
  const field = (name: string) => form.elements.namedItem(name) as HTMLInputElement;
  if (!status) return;
  const [y, m, d] = field("day").value.split("-").map(Number);
  const [hh, mm] = field("time").value.split(":").map(Number);
  const start = new Date(y, m - 1, d, hh, mm);
  if (!Number.isNaN(start.getTime()) && !timeExists(y, m, d, hh, mm)) {
    status.textContent = "The clocks change at that time on that day, so it does not exist. Pick a time a little earlier or later.";
    return;
  }
  if (Number.isNaN(start.getTime()) || start <= new Date()) {
    status.textContent = "Pick a day and time that haven't happened yet.";
    return;
  }
  const latest = lastDay(new Date());
  let file: string;
  try {
    if (start >= new Date(latest.getFullYear(), latest.getMonth(), latest.getDate() + 1)) throw new RangeError("Too far ahead");
    file = reminderFile(start, location.href.split("#")[0]);
  } catch {
    status.textContent = "Pick a day within the next year.";
    return;
  }
  const blob = new Blob([file], { type: "text/calendar" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "fingerspelling-reminder.ics";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  update((s) => {
    s.reminded = true;
  });
  status.textContent = "Downloaded. Open the file to add it to your calendar.";
}

/** A form that copies a link with a friend's name in it. */
export function shareBox(id = "friend") {
  return `<form class="share" data-form="share">
    <label for="${id}">Send a friend their name</label>
    <div class="line-field"><input id="${id}" name="friend" maxlength="30" autocomplete="off" spellcheck="false" placeholder="Their name"><button class="btn line" type="submit">Copy link</button></div>
    <p class="status" role="status"></p>
  </form>`;
}

/* The two cards at the end of the home and of "You can spell": spell another name, and send a friend theirs. */
export const moreCards = () => `<div class="cards">
      <form class="card c3" data-form="spell">
        <label for="another">Spell another name</label>
        <div class="line-field"><input id="another" name="word" maxlength="30" autocomplete="off" spellcheck="false" placeholder="Any name or word"><button class="btn" type="submit">Sign it</button></div>
        <p class="status" role="status"></p>
      </form>
      <div class="card c4">${shareBox("friend-home")}</div>
    </div>`;
