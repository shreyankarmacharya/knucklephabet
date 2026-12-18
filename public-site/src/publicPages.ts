import { D } from "./data";
import { ALL } from "./letters";
import type { Page } from "./router";
import { chart, comparePath, instruction, letterPath } from "./screens/guides";
import { home } from "./screens/home";
import { about, privacy } from "./screens/pages";
import { describe, list, U } from "./view";

export interface PublicPage extends Page {
  path: string;
  title: string;
  description: string;
  letters?: string;
}

function guide(letters: string, path: string, title: string, answer: string): PublicPage {
  return { path, title, description: answer, letters, render: () => instruction(letters, title, answer) };
}

export const publicPages: PublicPage[] = [
  {
    path: "/", title: "Learn the ASL alphabet and spell your name",
    description: "Practise ASL fingerspelling for free. Type your name to see each handshape, then sign to your webcam for feedback. Your video stays on your device.",
    ...home,
  },
  {
    path: "/alphabet/", title: "ASL alphabet chart with all 26 handshapes",
    description: "See A to Z in American Sign Language. Choose a drawing for signing instructions, compare similar letters and learn how J and Z move.",
    render: chart,
  },
  ...ALL.map((l) => guide(l, letterPath(l), `How to sign the letter ${U(l)} in ASL`, describe(l))),
  ...D.CONTRASTS.map(({ letters, difference }) =>
    guide(letters, comparePath(letters), `How to tell ${list(letters)} apart in ASL`, difference)),
  {
    path: "/about/", title: "About Knucklephabet",
    description: "How Knucklephabet checks ASL fingerspelling, what it can miss, where the drawings and training data came from and how to send corrections.",
    ...about,
  },
  {
    path: "/privacy/", title: "Privacy and webcam use",
    description: "See how Knucklephabet reads your hand on your device, what your browser saves and how to clear your name and progress.",
    ...privacy,
  },
];

export function pageForPath(path: string) {
  const directory = path.replace(/\/index\.html$/, "/");
  return publicPages.find((page) => page.path === directory);
}

export const pageTitle = (page: PublicPage) => page.path === "/about/" ? page.title : `${page.title} | Knucklephabet`;
