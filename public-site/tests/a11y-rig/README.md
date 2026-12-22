# Browser test rig

Scripts that drive a real headless Chrome through the site over the DevTools protocol. They need no test framework: each script prints its results, and the ones that check something print `FAIL` or a non-empty `errors` list when it breaks. They need Chrome and a recent Node (the scripts use the built-in WebSocket).

## Running

```sh
cd public-site
npm run rig                     # builds the test site, then runs every checking script one after another
```

Or one script at a time:

```sh
cd public-site
npm run build:test              # the rig needs the test build, which exposes hooks and uses a pretend camera
cd tests/a11y-rig
node smoke.mjs                  # any script below
```

Run the scripts one after another, never several at once: in parallel they slow each other down and timing checks fail at random.

- `RIG_DIST` points at another build folder (default `dist-test`). Use it to run the checks against an older build and watch them fail.
- `CHROME_PATH` sets the Chrome binary (default: Google Chrome on macOS).
- Run scripts from this folder: `audit.mjs`, `keyboard.mjs` and `modes.mjs` write to paths relative to the working directory.
- `lib.mjs` is the shared helper (static server, Chrome launcher, scenes, the pass and fail counting of the regression scripts). It is not run directly.
- `all.mjs` runs the checking scripts in turn and exits non-zero if any failed. `npm run rig` calls it.

## Scripts

| Script | What it checks |
| --- | --- |
| `smoke.mjs` | Opens every named scene and prints its route, title and heading. `errors:` must be `[]`. |
| `journeys.mjs` | Keyboard-only journeys (first visit, lesson, quiz, camera gate, hand switch, skip link) and where focus lands after each step. |
| `shape.mjs` | The privacy page's "shape of your hand" link opens the box and "Back to reading" returns to the same scroll position, by mouse and keyboard, at laptop and phone sizes. Prints `FAIL` lines. |
| `camera.mjs` | The real camera path end to end with Chrome's fake camera: streams opened and closed, blocked and missing cameras, switching off. |
| `qa-fixes.mjs` | Regression checks for bugs fixed after a QA pass. Each section names the behaviour it protects. |
| `followup.mjs` | Regression checks for bugs fixed after a second QA pass. `node followup.mjs reminder` runs only the sections whose names contain that word. |
| `privacy.mjs` | The first-visit privacy popup: when it opens, how it closes, that it stays closed, and that on a phone it waits for the laptop warning. |
| `letter.mjs` | Practising one letter alone: the two ways to go again, nothing leading to another letter, J and Z, camera off, phone, first-run setup, bad addresses, and that a retry waits for the hand to leave the letter just passed. |
| `escape.mjs` | Text from outside the site (the saved name, the name box, the address, the camera's error message) never becomes HTML on any page. |
| `keyboard.mjs` | Tab order on every scene, unreachable controls, missing or low-contrast focus rings. Writes `keyboard.json`. |
| `audit.mjs` | Text contrast, tap-target sizes, headings, landmarks and copy rules on every scene. Writes `audit.json`. |
| `fit.mjs` | Every lesson, quiz and comparison screen fits the window at laptop sizes and never scrolls sideways at any size. |
| `zoom.mjs` | Sideways scroll, clipped text and tiny controls at browser zoom levels up to 400%, and at phone and tablet sizes. |
| `spacing.mjs` | Pages still work with the text-spacing overrides from WCAG 1.4.12 (clipping, overlap, spill). |
| `modes.mjs` | Dark mode, forced colours, colour-blindness emulation and theme overrides. Saves screenshots to `shots/` (create the folder first). |
| `names.mjs` | What the name box does with accents, hyphens, spaces, non-Latin text and digits. |

## Output files

`audit.json`, `keyboard.json` and `shots/` are baselines you can diff between runs. They are git-ignored, so each run overwrites your local copy.
