#!/bin/bash
# get-models.sh [--training]: fetches the models into models/ and checks every file. What is there already is kept. --training: the checkpoints too.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/../models"
OURS=https://github.com/pannoesis/case.ocr/releases/download/weights-v1
INDRA=https://huggingface.co/datalab-to/indra-ocr/resolve/v1.1.0   # the version our readers were trained from and tested with
echo "The models are under the AI Pubs Open RAIL-M licence (modified), which limits their use: models/INDRA-MODEL-LICENSE.txt"
while read -r sum name; do
  case "$name" in *.pt) [ "${1:-}" = --training ] || continue;; esac
  if [ -e "$name" ] && echo "$sum  $name" | sha256sum -c --quiet - 2>/dev/null; then continue; fi
  case "$name" in *ethiopic*|*.pt|NOTICE.txt) from=$OURS;; *) from=$INDRA;; esac
  echo "$name"
  curl -fL --retry 8 --retry-delay 2 -C - -sS -o "$name.part" "$from/$name"
  echo "$sum  $name.part" | sha256sum -c --quiet - || { rm -f "$name.part"; echo "$name did not arrive whole. Run this again."; exit 1; }
  mv "$name.part" "$name"
done < SHA256SUMS
echo "All models are here."
