/* Small pieces of HTML and wording that every screen uses. */
import { D, HANDS } from "./data";
import { lessonOf, S } from "./progress";

export const U = (s: string) => s.toUpperCase();
export const list = (letters: string | string[]) => {
  const a = [...letters].map(U);
  return a.length < 2 ? a.join("") : a.slice(0, -1).join(", ") + " and " + a.at(-1);
};
export const plural = (n: number, one: string, many = one + "s") => (n === 1 ? one : many);
/* Every value put into the page's HTML is either letters a to z, the site's own text, or passes through here. */
export const esc = (s: unknown) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c] ?? c);

export const describe = (l: string) => D.HANDSHAPES[l] || D.MOTION[l];
export const hard = (l: string) => D.HARD_TO_READ.includes(l);
export const rivalOf = (l: string): string | undefined => Object.keys(D.MISREADS[l] || {})[0];

export const colourOf = (l: string) => "c" + ((lessonOf(l) % 5) + 1);

/* A drawing that takes the current text colour, so it works on any ground and theme. */
export function hand(letter: string, cls = "", label?: string) {
  const src = HANDS[letter];
  const name = label === "" ? 'aria-hidden="true"' : `role="img" aria-label="${esc(label || "Handshape for " + U(letter))}"`;
  if (!src) return `<span class="hand missing ${cls}" ${name}>${U(letter)}</span>`;
  return `<span class="hand ${cls}${letter === "z" ? " fixed" : ""}" ${name} style="--h:url('${src}')"></span>`;
}

/* Drawings mirror for left-handed signers, so the picture matches their own hand. */
const handLabel = () => `Signing hand: ${S.left ? "left" : "right"}`;
export const handSwitch = () => `<button class="handed" data-do="handed" data-k="handed">${handLabel()}</button>`;

/** Applies the signing hand and the theme to the whole page. */
export function theme() {
  document.documentElement.classList.toggle("left", !!S.left);
  document.documentElement.style.colorScheme = S.theme === "system" ? "light dark" : S.theme;
  // The drawings flip with the class above, and the camera asks for the hand on every frame, so only the button's words change.
  const button = document.querySelector('[data-do="handed"]');
  if (button) button.textContent = handLabel();
}

/* Camera practice is for laptops and desktops at first launch. Ask about the pointer, not the width, so a zoomed-in laptop
   stays a laptop and a phone held sideways stays a phone. */
export const phoneQuery = import.meta.env.SSR ? null : matchMedia("(any-pointer: fine)");
export const phone = () => phoneQuery?.matches === false;

/* The pretend buttons and the Mockup controls panel are test-only. They are for the rig ("test") and the owner's private
   build ("testing"). The public site has neither. */
export const TOOLS = import.meta.env.MODE === "test" || import.meta.env.MODE === "testing";

/* The page is built once, so a missing element is a bug in index.html, not something to recover from. */
export const byId = (id: string): HTMLElement => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} is missing from the page`);
  return el;
};
