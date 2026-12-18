# ASL Hands sign check: verdicts and drop list (2026-12-11)

The blind sign check required by `docs/preregistration-asl-hands.md`, done before any letter model read an ASL Hands photo. Verdicts and sheets stay in `~/Datasets/asl-hands/sign-check/` (`verdicts.csv`, `verdicts.md`), outside the repo.

## How it was done

- One photo per person and letter: the middle file of the sorted list, recorded in `sheet-photos.csv`. Sheets made by `scripts/asl_hands.py`.
- Judged by a separate AI session that saw only the sheets, the early prototype's handshape descriptions (removed since; in git history), and 13 full-size photos of cells it could not read. It saw no detection figures, landmarks or model output.
- 15 people: folder 8 is a copy of folder 3 and was left out (see the amendment in the preregistration).
- One difference from the rule's wording: the judge was told to mark a correctly formed letter that only faces another way as `correct` with an orientation note, rather than `wrong`. The rule's second drop line was written to catch a set-wide convention difference. The notes below show none: G and H point sideways, P points forward or sideways with the middle finger down, and Q points down, which are the standard orientations.

## Verdicts

| Verdict | Cells |
|---|---|
| correct | 327 |
| borderline | 2 (H15 B fingers spread; H07 P loose) |
| wrong | 0 |
| can't tell | 3 (H10 N, H09 T, H12 W) |
| no photo | 28 (folders 9, 12 and 13 lack those letters) |

Confidence over the 332 judged cells: 202 high, 90 medium, 40 low.

## Drop list

**None.** No person-letter was judged `wrong`, so no person-letter is dropped, and no letter is judged `wrong` for at least half of the people, so no letter is dropped for everyone.

## Caveats for reading the results later

- **M, N and T could not really be checked.** The thumb, which is the only thing that separates M, N, S and T, is hidden or a few pixels wide in most photos. The judge marked them `correct, low` when the fist was consistent with the letter. 11 of 15 M cells, 13 of 15 N cells and 10 of 15 T cells are low confidence. N and T are among the letters the friends' scores showed failing, so any change on them should be read with this in mind.
- **K versus V is not fully confirmed:** the thumb touching the middle finger is rarely visible.
- **H06 looks mirrored** (G, H and P point the other way, and the L thumb points left). Its most common hand label is left, and the features mirror left hands, so it is used as recorded.
- One photo per person-letter was judged. A person who changed shape within a letter's 100 photos could slip through.
