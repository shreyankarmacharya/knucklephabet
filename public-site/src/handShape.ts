import shape from "./assets/hand-shape.json";

/** The bones between the 21 hand points, the same pairs MediaPipe draws (a test checks them against its list). */
export const BONES: readonly (readonly [number, number])[] = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 9], [9, 13], [13, 17], [0, 17],
  [5, 6], [6, 7], [7, 8],
  [9, 10], [10, 11], [11, 12],
  [13, 14], [14, 15], [15, 16],
  [17, 18], [18, 19], [19, 20],
];

type Dots = readonly (readonly number[])[];

/** One recorded frame of a hand, as it looks in the mirrored camera preview, drawn as dots and bones in the page's ink colour. */
export function handShapeSvg(letter: string = shape.letter, points: Dots = shape.points): string {
  const lines = BONES.map(([a, b]) => `<line x1="${points[a][0]}" y1="${points[a][1]}" x2="${points[b][0]}" y2="${points[b][1]}"/>`).join("");
  const dots = points.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="0.018"/>`).join("");
  return `<svg class="hand-shape" viewBox="0 0 1 1" role="img" aria-label="The letter ${letter.toUpperCase()} as 21 points joined by lines">${lines}${dots}</svg>`;
}

export const SHAPE_LETTER: string = shape.letter;
