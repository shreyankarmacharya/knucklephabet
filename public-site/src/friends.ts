/* The "friends" build only: a welcome for the friends who test the private copy, once per browser. */
export {}; // A module, so it is loaded on its own when imported, and its names stay its own.
const KEY = "ft-friends-welcome";

let seen = false;
try {
  seen = localStorage.getItem(KEY) === "1";
} catch {}

if (!seen) {
  document.body.insertAdjacentHTML(
    "beforeend",
    `<dialog id="friends-note" aria-labelledby="friends-title">
      <p class="friends-links">Read the <a href="#/about">About</a> and <a href="#/privacy">Privacy</a> pages.</p>
      <h2 id="friends-title">Dear Day 1s,</h2>
      <p>Thank you for trying Knucklephabet before anyone else. This is a private test copy of the site, kept separate from the public release, so click around and try to break things.</p>
      <p>Like the real site, everything runs on your own laptop. Your camera picture is never recorded or sent anywhere, and your progress stays in this browser.</p>
      <p>This copy runs separately from the public release, and the site never keeps anything about you. So even if the public site were ever hacked, no information about you could be taken from it.</p>
      <p>Please tell me anything that confused you.</p>
      <button class="btn" type="button" autofocus>Let's go</button>
    </dialog>`,
  );
  const note = document.getElementById("friends-note") as HTMLDialogElement;
  // Either link closes the welcome too, so the page it opens is not hidden behind it.
  note.querySelectorAll("button, a").forEach((el) => el.addEventListener("click", () => note.close()));
  note.addEventListener("close", () => {
    try {
      localStorage.setItem(KEY, "1");
    } catch {}
    document.getElementById("main")?.focus({ preventScroll: true });
  });
  // On a phone the laptop warning comes first, and this welcome follows once it is closed.
  const phoneBar = document.getElementById("phone-notice") as HTMLDialogElement | null;
  if (phoneBar?.open) phoneBar.addEventListener("close", () => note.showModal(), { once: true });
  else note.showModal();
}
