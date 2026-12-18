#!/usr/bin/env bash
# Runs one preregistered test from docs/preregistration-p2.md, once: "p2" or "p3" (p3's 11 new letters).
# p2 recorded on the friends page as p6, which is held out of training, so its takes are read from there.
# p3's new letters were recorded on 2026-12-15 (under p7, renamed) and kept out of own-recordings until the
# friends retrain had run, so they are read from p3-new-letters. The ASL-HG model is no longer the shipped
# file, so it comes from the last commit that shipped it; the friends model now shipped is an added comparison.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA="$HOME/Datasets/own-recordings"
BEFORE_SHA=2be0ba6ac6ca8664f74879703f6aa526163f4364
ASL_HG_SHA=426b1382cc043317fcb90038d64da7b7bad196ab
FRIENDS_SHA=e2b89e95e37963b50e590dc5fe0f096d86ceea73
P3_NEW=BCFGHIKLPQY

case "${1:-}" in
  p2) out=results/p2-new-person.md; person=p6; DATA="$HOME/Datasets/held-out-recordings"; letters=() ;;
  p3) out=results/p3-new-letters.md; person=p3; DATA="$HOME/Datasets/p3-new-letters"; letters=(--letters "$P3_NEW") ;;
  *) echo "usage: $0 p2|p3" >&2; exit 2 ;;
esac

if [ -e "$out" ]; then
  echo "$out already exists. Each test runs once; see docs/preregistration-p2.md." >&2
  exit 1
fi

if [ "$1" = p2 ]; then
  ls "$DATA"/p6_letter_*.json >/dev/null 2>&1 || { echo "No p6 letter takes in $DATA. Run scripts/pull_friends.py first." >&2; exit 1; }
else
  missing=""
  for c in $(echo "$P3_NEW" | tr 'A-Z' 'a-z' | fold -w1); do
    ls "$DATA"/p3_letter_"$c"_*.json >/dev/null 2>&1 || missing="$missing $c"
  done
  [ -z "$missing" ] || { echo "No p3 takes in $DATA for:$missing" >&2; exit 1; }
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
git show 2c4d9b0:site/public/models/letters.onnx > "$tmp/before-asl-hg.onnx"
git show e45286a:site/public/models/letters.onnx > "$tmp/asl-hg.onnx"
cp models/letters.onnx "$tmp/friends.onnx"
for pair in "before-asl-hg.onnx $BEFORE_SHA" "asl-hg.onnx $ASL_HG_SHA" "friends.onnx $FRIENDS_SHA"; do
  set -- $pair
  [ "$(shasum "$tmp/$1" | cut -d' ' -f1)" = "$2" ] || { echo "$1 is not sha1 $2; stopping." >&2; exit 1; }
done

uv run python scripts/new_person.py --person "$person" --data "$DATA" "${letters[@]+"${letters[@]}"}" \
  --model "before ASL-HG (preregistered)=$tmp/before-asl-hg.onnx" \
  --model "ASL-HG (added comparison)=$tmp/asl-hg.onnx" \
  --model "friends retrain, shipped (added comparison)=$tmp/friends.onnx" \
  --out "$out"
echo "Wrote $out"
