# Learner mistakes seen in friends' letter takes (for designing the tutor)

What this is: handshape flaws that real beginners made, and how the letter model reacted to them. The tutor's hints and drills can target these. Written 2026-12-10.

## Where it comes from

- The training friends p7, p8, p11 and p12 recorded the still letters on the friends page. The shipped letter model (sha1 `426b1382`) read some letters poorly for them (`results/p7-new-person.md`, `results/p8-new-person.md`, `results/p11-new-person.md`, `results/p12-new-person.md`). Round 1 covered p7 and p12, round 2 covered p8 and p11.
- Each letter below 80% per frame, plus 3 random letters the model read at 97% or better, was drawn as a hand skeleton (4 frames per take, front and side view) and judged blind by a separate review. The judge saw the intended letter but not the model's scores, and did not know which letters were the check letters.
- Limits: the judge was an AI reading stick-figure hands from MediaPipe points, not video and not a fluent signer. Most verdicts are medium or low confidence. Four people only. Treat these as leads for the tutor, not proof.
- The held-out people (p4, p6, p9) were not looked at.

## The overall answer

Of 26 letters the model misread (17 in round 1, 9 in round 2), the friend signed 14 correctly (the model is wrong), 9 had a flaw that matches what the model read (both share the blame), 2 were signed wrong, and 1 could not be judged. The 12 check letters came out 7 correct and 5 borderline, all 5 for small thumb details, and none wrong, so the judge was strict rather than lenient. So most misreads are the model's fault, but a learner's small flaw often pushes the model to the exact wrong letter.

## Flaws that match the model's misread (both share the blame)

| Letter | Who | What the learner did | Model's accuracy, most common misread | Tutor idea |
|---|---|---|---|---|
| C | p7, p8 (both takes) | Palm faced the camera instead of the side; fingers spread (p7) or hooked at the tips (p8). The most common flaw: 2 of 4 friends | p7 26%, read as E 67%; p8 27%, read as O 53%, E 20% | "Turn your hand so the camera sees the side of the C, like a curve opening to the side." |
| N | p7 | Held A or T for the first seconds, then settled into N | 65%, read as M 22%, E 12% | Judge the held shape after it settles; hint "thumb goes between the middle and ring fingers, under two fingers". |
| E | p7, p8 | Loose E: fingertips held above the thumb instead of resting on it (p7). Thumb level with or above the fingertips, leaning to S, and settling into E only after a few seconds (p8) | p7 58%, read as O 17%, S 15%; p8 49%, read as S 46% | "Rest your fingertips on your thumb, with the thumb tucked underneath." |
| H | p12 | Turned upright for part of the take, which is the U shape | 22%, read as U 44% | "Point your two fingers sideways, not up. Upright is U." |
| Y | p12 | Thumb tucked in some frames, which makes I | 43%, read as I 47% | "Stretch your thumb out as well as your pinky." |
| G | p12 | Hand turned upward partway through | 36%, read as X 56% | "Keep your index and thumb pointing sideways, parallel." |
| P | p12 | Index pointed up instead of forward, close to K | 78%, read as T 14% | "P is K tipped forward: point your index toward the camera and your middle finger down." |

## Signed wrong

| Letter | Who | What the learner did | Model |
|---|---|---|---|
| X | p7 | Index held straight up instead of hooked, which is D | Read as D 35%, so the model was right to complain |
| P | p11 | Thumb stretched sideways with fingers hanging down in 3 of 4 frames (low confidence: the tracker failed on 118 of 187 frames) | 42%, read as Y 51% |

p7's X take is left out of training (owner's decision, 2026-12-10), because it is labelled X but shows D. p11's P is weak evidence, so it is not treated as settled; the usual take review decides what of it trains.

## Small flaws the model ignores

On letters the model reads at 97% or more, the judge still flagged the thumb:

| Letter | Who | Flaw |
|---|---|---|
| B | p7 and p12 | Thumb stands up beside the index instead of folding across the palm |
| A | p7, p11 | Thumb held away from the side of the index (p7) or pointing straight up (p11) instead of resting against it |
| I | p11 | Thumb raised beside the fist in some frames instead of across the fingers |

The model cannot be relied on to catch these, so the tutor would need a handshape picture or a written tip to teach them.

## Signed correctly, model still wrong

p7: K, P, Y. p8: N, P, X. p11: N, S, T. p12: E (both takes), M, R, T, U. N, P and T each appear for two friends, and S, T and N all belong to the fist family the model mixes up, so these are model weaknesses, not learner ones. For these the tutor's "check this one" would be a false alarm for the learner. Retraining with these takes is meant to fix that.

## Could not be judged

p12's A: the frames disagree (thumb splayed, index raised in one frame).
