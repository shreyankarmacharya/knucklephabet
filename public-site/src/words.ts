import { speller } from "./letters";

/* Common short words, so "learn these letters and you can spell ..." has real words to offer. */
const WORDS = `saw was law lab ball wall well bell bill will slam swam lamb balm mall bib sob bob mob mom sum sun fun run ran can cat cut cup cap map mad man men met net new now not nod pot pop pen pin pig dig dog dot dad day did eat ear eye egg end fly fig fan far fat gap gas get got gum guy had ham hat hay hen hip hit hot hug ice ink jam jar jet job joy key kid kit lap leg let lid lip log lot low mud nap nut oak odd oil old out owl pad pan pat paw pay pea pet pie pit rat raw red rib rob rod row rub rug sad sat say sea see set she shy sip sit sky son tab tag tan tap tea ten the tie tin tip toe ton top toy try tub two use van vet wag war wax way web wet who why win won yes yet you zip zoo bake band bank bark barn base bath bird blue boat book bowl cake call calm camp card care clap club coat cold cook cool corn crab dark deal desk dish door down draw drum duck farm fast fish flag food foot frog gift girl glad goat gold good hand help home hope horse house jump kind king lamp land last late leaf lion list lock long look love mail milk moon name nest nice nose park pink plant play rock room rose sand ship shoe show sing skin slow small smile snow song star swim tall team tree walk warm wash wave wind wing wish wolf wood word work yard year`.split(" ");

type Tried = (letter: string) => boolean;

/* Words whose every letter the learner has met. */
export const spellableWords = (tried: Tried): string[] => WORDS.filter((w) => speller(w).every(tried));

/* The words a lesson would newly unlock: they use a letter from the group, and every other letter is already met or in the group too. */
export const unlockedBy = (group: string, tried: Tried): string[] =>
  WORDS.filter((w) => {
    const ls = speller(w);
    return ls.some((l) => group.includes(l) && !tried(l)) && ls.every((l) => tried(l) || group.includes(l));
  })
    .sort((a, b) => b.length - a.length || a.localeCompare(b))
    .slice(0, 3);
