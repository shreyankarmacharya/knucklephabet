/* What the forms do: the name box, "Spell another name", "Send a friend their name" and the calendar reminder. */
import { nameLetters, nameNote, nameSet } from "../names";
import { screen } from "../screen";
import { byId, U } from "../view";
import { chooseName, columns } from "./common";
import { nameLine } from "./home";
import { makeReminder } from "./results";

const inviteFor = (raw: string) => location.href.split("#")[0] + "#/hi/" + nameLetters(raw).join("");

/* Copying can take a moment. By the time it ends, the learner may have typed another name, or the screen may have been
   drawn again, so the answer goes to the field as it is now, and only if that field still makes the same link. */
async function copyLink(fieldId: string, url: string, note: string) {
  let said: string;
  try {
    await navigator.clipboard.writeText(url);
    said = "Link copied. Paste it into a message." + (note ? " " + note : "");
  } catch {
    said = "Copy this link: " + url + (note ? ". " + note : "");
  }
  const field = document.getElementById(fieldId);
  const status = field?.closest("[data-form]")?.querySelector(".status");
  if (field instanceof HTMLInputElement && status && inviteFor(field.value) === url) status.textContent = said;
}

/** The name box, as the learner types: the hands and the notes under it change without redrawing the screen. */
function typingName(field: HTMLInputElement) {
  screen.nameDraft = field.value;
  const letters = nameLetters(field.value);
  byId("strip").innerHTML = columns(letters);
  byId("line").textContent = nameLine(letters);
  const go = byId("go");
  go.hidden = !letters.length;
  // The link carries the name, so opening it in a new tab, before sending, still opens this name.
  go.setAttribute("href", `#/sign/${nameSet(letters)}/0`);
  byId("fix").textContent = nameNote(field.value);
}

function spellForm(form: HTMLFormElement) {
  const raw = (form.elements.namedItem("word") as HTMLInputElement).value;
  const letters = nameLetters(raw);
  const status = form.querySelector("#fix, .status");
  if (!status) return;
  if (!letters.length) {
    status.textContent = nameNote(raw) || "Type a name first.";
    return;
  }
  const note = nameNote(raw);
  // The first-visit box explains changes as you type. Anywhere else, say what will change before going on.
  if (note && !form.querySelector("#fix") && form.dataset.confirm !== raw) {
    form.dataset.confirm = raw;
    status.textContent = `${note} Press Sign it again to go on with ${U(letters.join(""))}.`;
    return;
  }
  chooseName(raw.trim());
  screen.nameDraft = null;
  location.hash = `#/sign/${nameSet(letters)}/0`;
}

function shareForm(form: HTMLFormElement) {
  const status = form.querySelector(".status");
  const field = form.elements.namedItem("friend") as HTMLInputElement;
  const raw = field.value;
  if (!status) return;
  if (!nameLetters(raw).length) {
    status.textContent = nameNote(raw) || "Type their name first.";
    return;
  }
  void copyLink(field.id, inviteFor(raw), nameNote(raw));
}

export function watchForms() {
  document.addEventListener("input", (e) => {
    const field = e.target;
    if (!(field instanceof HTMLInputElement)) return;
    if (field.id === "name") return typingName(field);
    // A message under a form was about the old text, so it goes as soon as the text changes.
    const form = field.closest<HTMLElement>("[data-form]");
    const status = form?.querySelector(".status");
    if (!form || !status) return;
    delete form.dataset.confirm;
    status.textContent = form.dataset.form === "spell" ? nameNote(field.value) : "";
  });

  /* "Sign it with me" is the moment the typed name becomes the name. */
  document.addEventListener("click", (e) => {
    if (e.target instanceof Element && e.target.closest("#go, #strip a") && screen.nameDraft !== null) {
      chooseName(screen.nameDraft.trim());
      screen.nameDraft = null;
    }
  });

  document.addEventListener("submit", (e) => {
    const form = e.target instanceof Element ? e.target.closest<HTMLFormElement>("form[data-form]") : null;
    if (!form) return;
    e.preventDefault();
    if (form.dataset.form === "remind") makeReminder(form);
    else if (form.dataset.form === "spell") spellForm(form);
    else shareForm(form);
  });
}
