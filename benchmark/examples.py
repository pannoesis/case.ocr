"""examples.py test_labels.csv: writes the README's example table from the predictions. The lines were drawn with random.Random(2026).sample."""

import csv
import sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from score import clean

HERE = Path(__file__).resolve().parent
LINES = [
    "hand_1521_line_5.png",
    "hand_2314_line_10.png",
    "hand_3016_line_9.png",
    "hand_3057_line_6.png",
    "typed_1749_line_8.png",
    "typed_2809_line_5.png",
]
SYSTEMS = (("CaseOCR", "case-ocr"), ("Tesseract", "tesseract"), ("Indra as published", "indra-published"))


def main():
    truth = {
        r["image_filename"]: clean(r["line_text"])
        for r in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig", newline=""))
    }
    read = {f: dict(l.rstrip("\n").split("\t") for l in open(HERE / "predictions" / f"{f}.tsv")) for _, f in SYSTEMS}
    for i, f in enumerate(LINES):
        print(f"![Line {i + 1}](docs/research/examples/line-{i}.jpg)\n\n| | |\n|---|---|")
        for n, s in SYSTEMS:
            said = clean(read[s][f]).split()
            right = {
                j
                for o in Levenshtein.opcodes(truth[f].split(), said)
                if o.tag == "equal"
                for j in range(o.dest_start, o.dest_end)
            }
            words = (
                w if j in right else f"**{w.replace('*', chr(92) + '*').replace('|', chr(92) + '|')}**"
                for j, w in enumerate(said)
            )
            print(f"| {n} | {' '.join(words)} |")
        print()


if __name__ == "__main__":
    main()
