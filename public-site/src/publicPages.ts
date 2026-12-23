import { D } from "./data";
import { ALL } from "./letters";
import type { Page } from "./router";
import { chart, CHART, comparePath, instruction, letterPath, letterPicture, type Picture } from "./screens/guides";
import { home } from "./screens/home";
import { about, privacy } from "./screens/pages";
import { describe, list, U } from "./view";

export interface PublicPage extends Page {
  path: string;
  title: string;
  description: string;
  letters?: string;
  /** The page's own picture, in place of the site's share image. */
  picture?: Picture;
  /** When the published page last changed in a way worth telling a search engine. */
  modified: string;
}

const UNCHANGED = "2026-12-18";
const REVISED = "2026-12-22";
/* The letters with a new drawing or clearer notes, and the chart that shows them. */
const REDRAWN = "2026-12-23";
const REDRAWN_LETTERS = "bcgijopq";

/* One letter. The words people search with are "sign language", so the title, heading and first sentence all use them. */
function letterGuide(l: string): PublicPage {
  const moving = !!D.MOTION[l];
  const sentence = `${U(l)} in American Sign Language (ASL): ${describe(l).replace(/^./, (c) => c.toLowerCase())}`;
  const heading = `How to sign the letter ${U(l)} in sign language (ASL)`;
  return {
    path: letterPath(l),
    title: `Letter ${U(l)} in sign language (ASL): ${moving ? "how to draw it" : "try it on your webcam"}`,
    description: moving ? sentence : sentence + " Check yours with your webcam, free.",
    letters: l, picture: letterPicture(l), modified: REDRAWN_LETTERS.includes(l) ? REDRAWN : REVISED,
    render: () => instruction(l, heading, sentence),
  };
}

function comparison({ letters, difference }: (typeof D.CONTRASTS)[number]): PublicPage {
  const title = `${list(letters)} in ASL: how to tell them apart`;
  return {
    path: comparePath(letters), title, description: difference + " Compare the drawings side by side.", letters, modified: REVISED,
    render: () => instruction(letters, title, difference),
  };
}

export const publicPages: PublicPage[] = [
  {
    path: "/", title: "Spell your name in ASL with free webcam practice",
    description: "Practise ASL fingerspelling for free. Type your name to see each handshape, then sign to your webcam for feedback. Your video stays on your device.",
    modified: REVISED,
    ...home,
  },
  {
    path: "/alphabet/", title: "American Sign Language (ASL) alphabet chart, printable",
    description: "All 26 letters of the American Sign Language (ASL) alphabet, with a free printable chart. Choose a letter for signing instructions and see how J and Z move.",
    picture: CHART, modified: REDRAWN,
    render: chart,
  },
  ...ALL.map(letterGuide),
  ...D.CONTRASTS.map(comparison),
  {
    path: "/about/", title: "About Knucklephabet",
    description: "How Knucklephabet checks ASL fingerspelling, what it can miss, where the drawings and training data came from and how to send corrections.",
    modified: UNCHANGED,
    ...about,
  },
  {
    path: "/privacy/", title: "Privacy and webcam use",
    description: "See how Knucklephabet reads your hand on your device, what your browser saves and how to clear your name and progress.",
    modified: UNCHANGED,
    ...privacy,
  },
];

export function pageForPath(path: string) {
  const directory = path.replace(/\/index\.html$/, "/");
  return publicPages.find((page) => page.path === directory);
}

export const pageTitle = (page: PublicPage) => page.path === "/about/" ? page.title : `${page.title} | Knucklephabet`;
