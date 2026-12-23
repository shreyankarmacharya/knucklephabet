export const LESSONS = ["blw", "aiv", "dfy", "oks", "cut", "egr", "hmq", "npx", "jz"];

export const MOTION: Readonly<Record<string, string>> = {
  j: "Start with I. Move your little finger down, then curve it toward your thumb side. Turn your forearm as you go, so you finish with your palm facing you.",
  z: "Point with your index finger. Draw a Z in the air, across the top, diagonally down and back, then across the bottom.",
};

/* What to do with your hand, above all where the drawing alone could mislead. */
export const TIPS: Readonly<Record<string, string>> = {
  a: "Let your thumb rest gently against the side of your index finger.",
  b: "Let your thumb fold across your palm.",
  c: "Leave a wide gap between your fingertips and thumb. The drawing shows it from the front, so the gap is hard to see. Some signers turn the hand to the side.",
  g: "Straighten your index finger fully. It looks short in the drawing.",
  i: "Rest your thumb against your folded index finger.",
  o: "Touch all four fingertips to your thumb. There is a round hole in the middle that the drawing hides.",
  p: "Fold only your ring and little fingers.",
  q: "In the drawing, the shorter one pointing down is your thumb, not your middle finger.",
};

export interface Contrast {
  after: number;
  letters: string;
  difference: string;
}

export const CONTRASTS: Contrast[] = [
  { after: 3, letters: "yi", difference: "Both lift the little finger. Only Y stretches the thumb out too." },
  {
    after: 4,
    letters: "as",
    difference: "The thumb rests beside the fist for A and across the front for S.",
  },
  {
    after: 4,
    letters: "kv",
    difference:
      "In K the thumb touches the middle finger between the raised fingers. In V it stays below them.",
  },
  {
    after: 5,
    letters: "ast",
    difference:
      "Follow the thumb. It sits beside the fist in A, across it in S and between the index and middle fingers in T.",
  },
  {
    after: 5,
    letters: "co",
    difference: "Keep the curve open for C. Bring the fingertips to the thumb for O.",
  },
  { after: 5, letters: "uv", difference: "The two raised fingers touch for U and spread apart for V." },
  {
    after: 6,
    letters: "coe",
    difference:
      "C leaves a gap. O closes into a circle. In E the fingertips bend down toward a tucked thumb.",
  },
  {
    after: 6,
    letters: "ru",
    difference: "Cross the two raised fingers for R. Hold them side by side for U.",
  },
  { after: 7, letters: "hu", difference: "Point the two fingers sideways for H and up for U." },
  {
    after: 7,
    letters: "gh",
    difference:
      "G extends the index finger alongside the thumb. H extends the index and middle fingers together.",
  },
  {
    after: 7,
    letters: "me",
    difference: "In M three fingers fold over the thumb. In a closed E the fingertips rest on it.",
  },
  {
    after: 8,
    letters: "mnt",
    difference: "Count the fingers over the thumb. Three for M, two for N and just the index finger for T.",
  },
  {
    after: 8,
    letters: "pkqg",
    difference: "Tip K forward until the middle finger points down for P. Tip G down for Q.",
  },
  { after: 8, letters: "xd", difference: "Hook the index finger for X and straighten it for D." },
];
