"""Single handwritten figures: those among the cut letters, and those of handwritten numbers whose ink falls apart into one piece a figure.

  python -m training.labels.digits          DATA/letters.npz + DATA/words.npy, words.json -> DATA/digits.npz

One writer in six is held back (held = 1) for test lines. Ours were also looked through by eye, and 17 scribbled ones left out.
"""

import json
import random

import cv2
import numpy as np

from training.config import DATA


def pieces(m, n):
    """The mask of each figure of a number of n, or None where the ink does not fall apart into just n pieces."""
    _, lab, st, _ = cv2.connectedComponentsWithStats((m > 90).astype(np.uint8), connectivity=8)
    B = []
    for i in sorted(range(1, len(st)), key=lambda i: -st[i, 2]):
        if st[i, 4] < 6:
            continue
        a, b = st[i, 0], st[i, 0] + st[i, 2]
        for q in B:
            if min(b, q[1]) - max(a, q[0]) > 0.3 * min(b - a, q[1] - q[0]):
                q[0], q[1] = min(a, q[0]), max(b, q[1])
                q[2].append(i)
                break
        else:
            B.append([a, b, [i]])
    if len(B) != n:
        return None
    out = []
    for a, b, ids in sorted(B):
        own = np.isin(lab, ids)
        q = m * (cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) * ((lab == 0) | own))
        ys = np.nonzero((q > 60).any(1))[0]
        out.append(q[max(0, ys[0] - 1) : ys[-1] + 2, max(0, a - 1) : b + 1])
    return out


def look(m):
    q = cv2.GaussianBlur(cv2.resize(m, (24, 32), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1)
    return (q - q.mean()) / (q.std() + 1e-6)


if __name__ == "__main__":
    z, found = np.load(f"{DATA}/letters.npz"), []
    for c, o, (w, h), who in zip(z["ch"], z["off"], z["wh"], z["who"]):
        if 48 <= c <= 57:
            found.append((chr(c), f"letters {who}", z["buf"][o : o + w * h].reshape(h, w)))
    looks, buf = [look(m) for *_, m in found], np.load(f"{DATA}/words.npy", mmap_mode="r")
    for who, t, o, h, w, _ in json.load(open(f"{DATA}/words.json")):
        if not (t.isascii() and t.isdigit()):
            continue
        for c, m in zip(t, pieces(np.array(buf[o : o + h * w]).reshape(h, w), len(t)) or []):
            q = look(m)
            same = any(float((q * p).mean()) > 0.93 for p, (d, *_) in zip(looks, found) if d == c)
            if m.shape[0] >= 14 and not same:  # the same figure off the same line comes once
                found.append((c, f"words {who}", m))
                looks.append(q)
    people = sorted({who for _, who, _ in found})
    held = set(random.Random(0).sample(people, len(people) // 6))
    size = np.array([m.shape[::-1] for *_, m in found], np.int32)
    np.savez_compressed(
        f"{DATA}/digits.npz",
        buf=np.concatenate([m.ravel() for *_, m in found]),
        off=np.concatenate(([0], np.cumsum(size.prod(1))[:-1])),
        wh=size,
        ch=np.array([ord(c) for c, *_ in found], np.int32),
        held=np.array([who in held for _, who, _ in found]),
    )
    print(len(found), "figures by", len(people), "writers")
