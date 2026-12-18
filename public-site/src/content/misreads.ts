// Shipped ASL-HG model, at least 10% of one person's frames in results/p*-new-person.md.
// Each entry names the single detail to compare after repeated readings of that letter.
export const MISREADS: Readonly<Record<string, Readonly<Record<string, string>>>> = {
  a: { t: "A keeps the thumb beside the fist. T tucks it between two fingers." },
  b: { c: "B has straight fingers. C curves them toward the thumb." },
  c: {
    b: "C curves the fingers. B holds them straight up.",
    e: "C leaves an open curve. E bends the fingertips toward the tucked thumb.",
    m: "C leaves the thumb visible. M folds three fingers over it.",
    o: "C leaves a gap. In O the fingertips touch the thumb.",
  },
  d: {},
  e: {
    o: "A closed E rests the fingertips on the tucked thumb. O brings the tips together in a circle.",
    s: "The thumb sits under the fingertips for E and across the fingers for S.",
  },
  f: { c: "In F the index finger touches the thumb. C leaves a gap." },
  g: { x: "G points the index finger sideways. X bends it into a hook." },
  h: {
    k: "H keeps the two extended fingers together. K has the thumb between them.",
    n: "H extends two fingers sideways. N folds them over the thumb.",
    u: "H points sideways. U points up.",
  },
  i: {},
  k: {
    d: "K raises two fingers. D raises only the index finger.",
    t: "K extends the index and middle fingers. T folds them into a fist.",
    x: "K keeps the index straight. X hooks it.",
  },
  l: { x: "L has a straight index finger. X hooks it." },
  m: {
    e: "M folds three fingers over the thumb. A closed E rests the fingertips on it.",
    o: "M hides the thumb under three fingers. O curves the fingers to meet its tip.",
  },
  n: {
    e: "N folds two fingers over the thumb. A closed E rests the fingertips on it.",
    m: "Two fingers cover the thumb in N. Three cover it in M.",
  },
  o: { e: "O forms a circle. In a closed E the fingertips rest on the tucked thumb." },
  p: {
    d: "P points the middle finger down. D curls it toward the thumb.",
    g: "P extends the middle finger down. G folds it in.",
    k: "P is K tipped forward so the middle finger points down.",
    t: "P extends the middle finger down. T folds it into a fist.",
    x: "P extends the index finger forward. X hooks it.",
    y: "P folds the little finger in. Y stretches it out.",
  },
  q: {
    o: "Q leaves the thumb and index apart. O joins their tips.",
    p: "Q points the index finger down. P points the middle finger down.",
    y: "Q folds the little finger in. Y stretches it out.",
  },
  r: {
    d: "R crosses two raised fingers. D raises only one.",
    m: "R crosses the index and middle fingers upright. M folds them over the thumb.",
    u: "R crosses the raised fingers. U keeps them side by side.",
  },
  s: { e: "S wraps the thumb across the fingers. E tucks it under the fingertips." },
  t: {
    n: "One finger covers the thumb for T. Two cover it for N.",
    s: "T tucks the thumb between the index and middle fingers. S wraps it across the front.",
  },
  u: {
    k: "U keeps the fingers together. K places the thumb between them.",
    r: "U holds the raised fingers side by side. R crosses them.",
  },
  v: {},
  w: {},
  x: {
    d: "X hooks the index finger. D points it straight up.",
    g: "X hooks the index finger. G extends it sideways.",
    q: "X hooks the index finger. Q points it down.",
    t: "X lifts a hooked index finger. T folds it over the thumb.",
  },
  y: { i: "Y stretches the thumb out. I keeps it against the folded fingers." },
};

// Under 60% smoothed accuracy for at least two people.
export const HARD_TO_READ = "pq";
