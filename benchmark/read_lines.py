#!/usr/bin/env python3
"""Reads pictures that hold one line each. Needs the models.    read_lines.py FOLDER [--no-letter-model] > mine.tsv

Prints the file name, a tab and the text. Whole pages are read by reader/doc.py.
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "reader")]
from decode import Decoder  # noqa: E402
from indra_ocr.rec_preproc import crop_line  # noqa: E402

from line_picture import ink_box, straight  # noqa: E402


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("folder", type=Path)
    a.add_argument("--no-letter-model", action="store_true")
    a.add_argument("--models", type=Path, default=ROOT / "models")
    a = a.parse_args()
    net = ort.InferenceSession(str(a.models / "rec_ethiopic.onnx"), providers=["CPUExecutionProvider"])
    letters = Decoder(str(a.models))
    for f in sorted(p for p in a.folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")):
        g = cv2.imread(str(f), 0)
        if g is None:
            continue
        g, box = straight(g, ink_box(g))
        x = np.asarray(crop_line(g, box, height=32, max_width=4096), np.float32)
        w = x.shape[1]
        page = np.zeros((1, 1, 32, -(-w // 8) * 8), np.float32)
        page[0, 0, :, :w] = x
        _, _, steps, blank, top, ids = net.run(None, {"x": page, "widths": np.array([w], np.int64)})
        n = int(steps[0])
        blank, top, ids = blank[0, :n], top[0, :n], ids[0, :n]
        if a.no_letter_model:
            s = ids[:, 0]
            text = "".join(letters.chars[i] for i in s[(s != 0) & np.concatenate(([True], s[1:] != s[:-1]))])
        else:
            text, _ = letters.top(blank, top, ids)
        print(f.name, re.sub(r"\s+", " ", text).strip(), sep="\t", flush=True)


if __name__ == "__main__":
    main()
