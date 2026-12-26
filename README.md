# Knucklephabet

## Spell your name in ASL

<a href="https://knucklephabet.vercel.app"><img src="docs/spell-sam.png" width="600" alt="Open Knucklephabet: the name Sam fingerspelled in ASL with hand drawings of S, A and M"></a>

<sub>"Sam", drawn like a mirror: what you see on your own camera.</sub>

**[Type your name and see it in hands](https://knucklephabet.vercel.app)**

Then sign it to your webcam on a laptop or desktop. The camera checks 24 letters; J and Z move, so you check those yourself. Hand tracking and the letter model both run in your browser, so your video never leaves your device.

Knucklephabet is a free website that teaches beginners the American Sign Language (ASL) fingerspelling alphabet. You can browse the [ASL alphabet chart](https://knucklephabet.vercel.app/alphabet/) and compare letters on a phone or with JavaScript off.

| A lesson | Your progress |
|---|---|
| ![The lesson for the letter B: a hand drawing and how to form it beside the camera view](docs/screenshots/lesson.png) | ![The home page: letters learned so far and the words they can spell](docs/screenshots/home.png) |

## Contents

- [Repository layout](#repository-layout)
- [Run the website](#run-the-website)
- [Run the Python tests](#run-the-python-tests)
- [Data](#data)
- [Contact](#contact)
- [Licence](#licence)
- [Third-party material](#third-party-material)

## Repository layout

| Path | Contents |
|---|---|
| `public-site/` | The website, written in TypeScript and plain JavaScript and built with Vite. |
| `models/` | The trained letter model, written by the training scripts and checked by the Python tests. The site ships its own copy of `letters.onnx`. |
| `scripts/` | Python for feature extraction, training, evaluation and ONNX export. |
| `tests/` | Python tests and their fixtures. |
| `docs/` | The data description, the feature specification and the rules written before each experiment. |
| `results/` | Reports from each experiment. Numbers only. |

## Run the website

Requires Node.js 22.12 or newer.

```bash
cd public-site
npm ci
npm run dev          # development server
npm run dev:testing  # the same site plus the test controls
npm run typecheck    # type check only
npm test             # unit tests
npm run build        # type check and production build into dist/
```

`npm run build` renders the home page, alphabet chart, letter guides, comparisons, About and Privacy as HTML. The public paths in `src/publicPages.ts` also supply the sitemap. Keep the revision dates in `src/seo.ts` tied to significant content changes. Name links, quizzes and progress still use fragments. The camera reader loads only when you start the camera.

Run `npm run preview` to check the production build, including real 404s. The deploy folder is the complete contents of `public-site/dist/`, including the generated subdirectories, verification file and `vercel.json`. The configuration keeps trailing slashes on page paths and caches fingerprinted assets for one year. No fallback rewrite is needed.

`npm run build:test` builds `dist-test/`, which the browser checks in `public-site/tests/a11y-rig/` run against. `npm run rig` builds it and runs every check. The checks need Chrome. Set `CHROME_PATH` if it is not in the default macOS location. See [public-site/tests/a11y-rig/README.md](public-site/tests/a11y-rig/README.md) for details.

## Run the Python tests

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest        # tests
uv run mypy          # type check
```

The tests use made-up fixtures and need no data.

## Data

No data is included in this repository.

The letter model is trained mainly on Google's [American Sign Language Fingerspelling Recognition](https://www.kaggle.com/competitions/asl-fingerspelling) competition data (CC BY 4.0), which records the hand positions of Deaf signers spelling words and phrases. The competition rules do not allow me to share this data, so you need to download it from Kaggle yourself. [docs/data.md](docs/data.md) explains how I split it and how to cite it.

Each competition clip is a whole phrase, not a single letter. To cut out the letters, I trained a helper model that reads whole words (`scripts/train_words.py`). `scripts/mine_letters.py` uses it to find where each letter is signed, and those moments become the letter model's training examples. The website itself only uses the letter model.

The letter model was also trained on webcam recordings from volunteers who agreed to it. These recordings are not public and are not in this repository. If you are a researcher or developer and would like them, you can contact me at [shreyankarmacharya@gmail.com](mailto:shreyankarmacharya@gmail.com). I will consider each request, but I cannot promise to share them.

The training scripts expect local data under `~/Datasets/`.

## Contact

Questions, corrections and requests for the volunteer recordings: [shreyankarmacharya@gmail.com](mailto:shreyankarmacharya@gmail.com).

## Licence

The code in this repository is released under the [MIT licence](LICENSE). The licence does not cover the third-party material below, which keeps its own terms.

## Third-party material

- **MediaPipe** hand landmark model and library: Apache 2.0. Licence and notices in `public-site/public/notices/`.
- **ONNX Runtime Web**: MIT. Licence and notices in `public-site/public/notices/`.
- **Hand drawings**: public domain, from Wikimedia Commons, with changes. Sources in `public-site/src/assets/hands/CREDITS.txt`, and the Gallaudet font's terms in `GALLAUDE.TXT` beside it.
- **Training data**: the letter model learned from the 2023 ASL Fingerspelling Recognition competition data and from ASL-HG, both CC BY 4.0. Neither is included here. Credits are in [docs/data.md](docs/data.md) (competition data), [results/asl-hg.md](results/asl-hg.md) (ASL-HG) and on the site's About page.
