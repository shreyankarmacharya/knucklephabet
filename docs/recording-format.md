# Recording format

Recordings are hand landmarks (tracked points on the hand), never video. Each finished take is one JSON file.

## Making recordings

The capture page that made these files was part of the early prototype in `site/`, removed in commit `ee3baa7`. To use it again, restore it from the commit before:

```bash
git checkout ee3baa7^ -- site
cd site
npm install
npm run dev
```

Open the address it prints (usually http://localhost:5173) and allow the camera. Enter a person code, pick the signing hand and tick the consent box.

| Key | What it does |
|---|---|
| Space | Start a take. In words mode, also stop it. Letter takes stop after 10 seconds |
| R | Discard the take in progress, or go back one item |
| S | Skip the current item |

The browser may ask whether the page can download several files. Allow it, or only the first take is saved.

A take is discarded, and nothing is saved, if the page is hidden, the camera fails or the video size changes during it.

The page downloads the tracking model from Google's servers when it loads. Camera frames and landmarks are not sent anywhere.

## Where to keep the files

Move them from Downloads to `~/Datasets/own-recordings/`, outside this repository. Never commit them. `.gitignore` blocks files with these names as a backstop.

Redoing an item that was already saved creates a second file. Delete the bad one when you move them.

## File name

`{person}_{kind}_{label}_{yyyymmdd-hhmmss}.json`, for example `p1_word_book_20260105-090307.json`. The time is local time.

## Contents

```
{
  "version": 1,
  "kind": "letter" | "word",
  "label": "a" | "book",
  "person": "p1",
  "signingHand": "right" | "left",
  "video": { "width": number, "height": number },
  "tracker": { "package": "@mediapipe/tasks-vision", "version": "x.y.z", "model": "hand_landmarker.task float16", "numHands": 2 },
  "recordedAt": "ISO 8601 string",
  "frames": [
    { "t": number,
      "hands": [ { "handedness": "Left" | "Right", "score": number, "landmarks": [[x, y, z], ...21] } ] }
  ]
}
```

| Field | Meaning |
|---|---|
| `label` | The letter or word the person was asked to sign, in lowercase |
| `person` | Anonymous code: `p` followed by up to 3 digits |
| `signingHand` | What was selected on the page, not what the tracker detected |
| `video` | Size of the raw camera stream in pixels, not the size shown on screen |
| `recordedAt` | When the take was started, in UTC |
| `t` | Milliseconds since the first frame of the take, from the video frame's own timestamp. The first frame is 0 |
| `hands` | Up to 2 hands. Empty when no hand was found. Every processed frame is saved |
| `handedness`, `score` | The tracker's left/right guess and its confidence in that guess |
| `landmarks` | 21 points in MediaPipe's order (0 is the wrist, 9 is the base of the middle finger) |

An extra field, `"timestampFallback": true`, appears only if the browser lacks `requestVideoFrameCallback`. Then `t` comes from the page's clock when each new frame was noticed, which is less precise.

## Reading the coordinates

- The preview on screen is mirrored, but the saved points are from the **unmirrored** camera frame.
- `x` is a fraction of the video width and `y` a fraction of the height, both measured from the top left. Values can fall slightly outside 0 to 1.
- `z` is depth relative to the wrist (smaller is closer to the camera), on roughly the same scale as `x`.
- Before comparing distances, multiply `x` and `z` by `width / height` (step 5 of the feature spec).
- The tracker's documentation says `handedness` refers to the signer's own hands for an unmirrored image, and the first real right-handed take agreed. Prefer `signingHand` when deciding whether to mirror a left-handed take.
- Frames arrive unevenly, so resample using `t` rather than assuming 30 frames per second.
