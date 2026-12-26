/* The pages that only explain: privacy and about. */
import { handShapeSvg, SHAPE_LETTER } from "../handShape";
import type { Page } from "../router";
import { screen } from "../screen";
import { shell } from "./common";

/* ---- Privacy: what the site does with a visitor's data, reachable from every footer and from the first-visit notice ---- */
export const privacy: Page = {
  render: () =>
    shell(
      "",
      `<div class="policy">
      <h1>Privacy</h1>
      <p class="lead">Knucklephabet has no accounts, no cookies, no ads and no analytics. It does not load anything from other websites.</p>
      <h2>Your camera</h2>
      <p>Your browser asks before the camera turns on. The picture is read on your device, by a hand tracker and a small letter model that run inside this page. No video, picture or reading is recorded or sent anywhere. The page also tells your browser not to let it make requests to other websites. You can also use the site without the camera.</p>
      <p>The letter model never sees the picture itself, only <span class="nowrap">${import.meta.env.SSR ? "the shape of your hand" : '<button class="inline" data-do="shape-open">the shape of your hand</button>'}:</span> the positions of 21 points on your wrist, finger joints and fingertips.</p>
      <h2>What the site saves</h2>
      <p>Your name, the letters you have practised, your settings, and whether you have read the privacy notice are saved in this browser, in its local storage. This is how the site remembers you next time. It stays on your device and is not sent to anyone.</p>
      <h2>Erasing it</h2>
      <p>Clear this site's data in your browser's settings, and the name, progress and settings are gone. Progress cannot be brought back afterwards. In a private window the browser may not keep any of it.</p>
      <h2>The host</h2>
      <p>The site is delivered by a hosting company. Like any website host, it sees details of each visit, such as your IP address, the page you asked for and your browser, and may keep them in its logs. The site itself does not add anything to those records.</p>
      <details id="hand-shape" class="shape">
        <summary><span>What the model sees</span></summary>
        <p>The hand tracker in your browser turns each camera frame into 21 points on your hand. The letter model gets only those points, as numbers. It never gets the picture, your face or the room. It also gets how near or far each point is, which this flat drawing does not show.</p>
        <figure>
          ${handShapeSvg()}
          <figcaption>One frame of the letter ${SHAPE_LETTER.toUpperCase()}, signed by me. The letter model gets only these 21 points.</figcaption>
        </figure>
        <button class="inline" data-do="shape-back">Back to reading</button>
      </details>
      <h2>Contact</h2>
      <p>For questions about privacy, email <a href="mailto:shreyankarmacharya@gmail.com">shreyankarmacharya@gmail.com</a>.</p>
    </div>`,
    ),
};

/* ---- Privacy page: the "what the model sees" box. It remembers where the reader was, so Back to reading can return to
   that spot. Plain scrolling, because a #link would change the page's address. Leaving the page forgets it. ---- */
const scrollMotion = (): ScrollBehavior => (matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth");
const shapeBox = () => document.getElementById("hand-shape") as HTMLDetailsElement | null;

export function openShape(button: HTMLElement) {
  const box = shapeBox();
  if (!box) return;
  screen.shapeFrom = button.getBoundingClientRect().top;
  box.open = true;
  box.scrollIntoView({ behavior: scrollMotion(), block: "start" });
  // The summary, so a keyboard or screen reader user lands where the page has moved to.
  box.querySelector("summary")?.focus({ preventScroll: true });
}

export function backToReading() {
  const button = document.querySelector<HTMLElement>('[data-do="shape-open"]');
  if (!button) return;
  // Put the phrase back at the height it was at, which is the same scroll position unless the page has changed height since.
  // Closing first: the box sits below the phrase, so the phrase does not move, and the reader is done with it.
  const box = shapeBox();
  if (box) box.open = false;
  if (screen.shapeFrom === null) button.scrollIntoView({ behavior: scrollMotion(), block: "center" });
  else scrollTo({ top: button.getBoundingClientRect().top + scrollY - screen.shapeFrom, behavior: scrollMotion() });
  button.focus({ preventScroll: true });
}

/* ---- About: what the site is, what it cannot do, and who and what it builds on ---- */
export const about: Page = {
  render: () =>
    shell(
      "",
      `<div class="policy">
      <h1>About Knucklephabet</h1>
      <p class="lead">Knucklephabet is a free practice tool for the ASL fingerspelling alphabet, made for complete beginners. You sign each letter to your webcam and the site tells you what it saw.</p>
      <h2>What it can and cannot do</h2>
      <p>It teaches the letters of the fingerspelling alphabet, one hand at a time. Fingerspelling is only a small part of ASL. ASL is a full language with its own grammar, and this site does not teach it. It is not a translator and it does not replace Deaf teachers.</p>
      <ul>
        <li>You practise signing letters to the camera. It does not teach you to read other people's fingerspelling.</li>
        <li>The camera checks 24 letters. J and Z are drawn in the air, so you check those two yourself.</li>
        <li>The camera can misread a correct sign, most often between look-alike letters. P and Q are the hardest for it. When it misreads you, you can compare with the drawing and mark the letter yourself.</li>
        <li>It was tested on 3 people it had never seen. On average it read the right letter in about 9 of every 10 camera readings, and for one of those people closer to 4 in 5. That is a small test, so treat it as a rough guide.</li>
        <li>For now it needs a laptop or desktop with a webcam. On a phone you can look around but not practise with the camera.</li>
      </ul>
      <h2>Learning more</h2>
      <p>The <a href="https://nad.org/?p=4375" target="_blank" rel="noopener noreferrer">National Association of the Deaf</a> suggests starting with a class, and practising with Deaf and hard-of-hearing people who know ASL. Classes are offered at community colleges, universities, libraries and other places. The NAD also explains <a href="https://nad.org/?p=4372" target="_blank" rel="noopener noreferrer">what American Sign Language is</a>. For a free chart of the alphabet, see the <a href="https://www.lifeprint.com/asl101/fingerspelling/" target="_blank" rel="noopener noreferrer">Lifeprint fingerspelling page</a> by Dr. Bill Vicars.</p>
      <h2>Privacy</h2>
      <p>The camera picture is read on your device and never leaves it. There are no accounts, and your progress is saved in this browser only. The <a href="/privacy/">privacy page</a> has the details.</p>
      <h2>Credits</h2>
      <p>Knucklephabet builds on the work of others.</p>
      <ul>
        <li>The letter model learned partly from hand points taken from <a href="https://www.kaggle.com/competitions/asl-fingerspelling/overview" target="_blank" rel="noopener noreferrer">American Sign Language Fingerspelling Recognition</a>, a 2023 Kaggle competition by Ashley Chow, Glenn Cameron, Manfred Georg, Mark Sherwood, Phil Culliton, Sam Sepah, Sohier Dane and Thad Starner. It is licensed <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>. I changed it: the hand points were extracted, adjusted and filtered, and single letters were picked out of it. Thank you to the Deaf signers who recorded it.</li>
        <li>It also learned from <a href="https://data.mendeley.com/datasets/j4y5w2c8w9/1" target="_blank" rel="noopener noreferrer">ASL-HG: American Sign Language Hand Gesture Image Dataset</a> by Md. Famidul Islam Pranto, Md. Rifatul Islam, Md. Ali Akbor, Nabonita Ghosh, Md. Rahatun Alam, Sudipto Chaki and Md Masudul Islam (Mendeley Data, 2025, DOI 10.17632/j4y5w2c8w9.1), licensed <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noopener noreferrer">CC BY 4.0</a>. I changed it: the photos were run through hand tracking and only the resulting hand points were used.</li>
        <li>The hand drawings are the WPClipart ASL letters, edited by Paul Sherman, from <a href="https://commons.wikimedia.org/wiki/File:Sign_language_A.svg" target="_blank" rel="noopener noreferrer">Wikimedia Commons</a>, in the public domain. They appear to be traced from the Gallaudet font by David Rakowski (1991). I changed them: some were flipped to match the camera preview, seven were redrawn and many others were revised. One Deaf signer has checked them. An ASL teacher has not.</li>
        <li>Hand tracking uses MediaPipe, under the Apache 2.0 licence (<a href="/notices/mediapipe-license.txt" target="_blank" rel="noopener noreferrer">licence</a>, <a href="/notices/mediapipe-notices.txt" target="_blank" rel="noopener noreferrer">notices</a>). The letter model runs on ONNX Runtime, under the MIT licence (<a href="/notices/onnxruntime-license.txt" target="_blank" rel="noopener noreferrer">licence</a>, <a href="/notices/onnxruntime-notices.txt" target="_blank" rel="noopener noreferrer">notices</a>).</li>
        <li>Thank you to the friends who recorded their hands for the letter model.</li>
      </ul>
      <h2>Who made it</h2>
      <p>I built Knucklephabet on my own, as a student learning to build software and machine learning. I am <a href="https://github.com/shreyankarmacharya" target="_blank" rel="noopener noreferrer">shreyankarmacharya on GitHub</a>. You can <a href="https://github.com/shreyankarmacharya/knucklephabet" target="_blank" rel="noopener noreferrer">read my code</a>. One Deaf signer has reviewed the site, and I fixed the errors he pointed out. No ASL teacher has reviewed it yet, so if something looks wrong, please email me.</p>
      <h2>Contact</h2>
      <p>For questions or corrections, email <a href="mailto:shreyankarmacharya@gmail.com">shreyankarmacharya@gmail.com</a>. I am also looking for volunteers willing to record their hands to help improve the letter model, and for ASL teachers or Deaf signers who would be willing to review the site.</p>
    </div>`,
    ),
};
