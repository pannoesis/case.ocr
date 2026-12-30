"""Real Fidel lines, cut the way Indra cuts them, with writers kept apart."""

import json
import os
import random
import re
import sys

import cv2
import numpy as np

from indra_ocr.rec_preproc import crop_line

from training.config import DATA

D = f"{DATA}/fidel"


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def ink_box(g):
    """The words' box on a line image: what the page detector would return. Its sizes are for a line 64 px high."""
    if g.shape[0] > 80:
        k = 64 / g.shape[0]
        return tuple(int(round(v / k)) for v in ink_box(cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)))
    bg = cv2.medianBlur(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 15)
    d = cv2.resize(bg, g.shape[::-1]).astype(np.float32) - g
    t = max(18.0, float(np.percentile(d, 99.5)) * 0.4)
    m = (d > t).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    H, W = g.shape
    keep = [s for s in st[1:n] if s[4] >= 5 and not (s[2] > 0.5 * W and s[3] < 0.2 * H)]  # not specks, not ruled lines
    if not keep:
        return 0, 0, W, H
    k = np.array(keep)
    area = k[:, 4].astype(float)
    y0, y1 = k[:, 1], k[:, 1] + k[:, 3]
    big = area >= np.median(area) * 0.5
    lo, hi = np.percentile(y0[big], 6), np.percentile(y1[big], 94)
    return int(k[:, 0].min()), int(lo), int((k[:, 0] + k[:, 2]).max()), int(max(hi, lo + 8))


def load(split, kinds=("handwritten", "typed"), limit=None):
    p = f"{D}/{split}.jsonl"
    if not os.path.exists(p):
        return
    with open(p) as f, open(f"{D}/{split}.bin", "rb") as b:
        for i, x in enumerate(f):
            try:
                r = json.loads(x)
            except ValueError:
                return  # the line being written now
            if not r["n"] or r["k"] not in kinds:
                continue
            b.seek(r["o"])
            g = cv2.imdecode(np.frombuffer(b.read(r["n"]), np.uint8), 0)
            if g is None:
                continue
            yield r, g
            if limit is not None and (limit := limit - 1) <= 0:
                return


def crop(g, height=32, jitter=None, max_width=4096):
    x0, y0, x1, y1 = ink_box(g)
    h = y1 - y0
    if jitter:
        j = lambda k: jitter.gauss(0, k) * h
        x0, y0, x1, y1 = x0 + j(0.1), y0 + j(0.06), x1 + j(0.1), y1 + j(0.06)
    return crop_line(g, (x0, y0, x1, y1), height=height, max_width=max_width)


if __name__ == "__main__":
    rows = list(load(sys.argv[1]))
    print(len(rows), "lines,", len({r["w_id"] for r, _ in rows}), "writers")
    random.Random(1).shuffle(rows)
    a = rows[:22]
    im = np.full((len(a) * 76, 1500), 128, np.uint8)
    for i, (r, g) in enumerate(a):
        x0, y0, x1, y1 = ink_box(g)
        g = g.copy()
        cv2.rectangle(g, (x0, y0), (x1, y1), 0, 1)
        g = cv2.resize(g, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA) if g.shape[1] > 1500 else g
        im[i * 76 : i * 76 + g.shape[0], : min(1500, g.shape[1])] = g[:, :1500]
        x = 255 - (crop(rows[i][1]) * 255).astype(np.uint8)
    cv2.imwrite(sys.argv[2], im)
    print("\n".join(f"{r['w_id']} {r['h']}x{r['w']} {norm(r['t'])}" for r, _ in a))
