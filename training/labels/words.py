"""Whole handwritten words cut out of real lines, by writer, so a drawn form can be filled in with real writing.

  python -m training.labels.words cut READER.pt [SECONDS]     from the lines clean.py keeps   -> OUT/words.jsonl (goes on where it stopped)
  python -m training.labels.words pack NAME                   -> NAME.npy (ink, 0-255, one row to a word) and NAME.json (text, writer, size, height on the line)
  python -m training.labels.words sheet NAME OUT.png

A word is taken only when the reader finds each of its letters where the label says, and white paper parts it from its
neighbours: a word with the wrong text would teach a wrong reading.
"""

import base64
import collections
import json
import os
import sys
import time
import zlib

import cv2
import numpy as np

from training.labels import clean
from training.recogniser import real
from training.labels.align import frames, lay, reader, room
from training.labels.letters import blobs, ink

TALL, MID, LOW, GAP = (
    48,
    0.75,
    0.25,
    0.16,
)  # line height kept; a word's middle and least chance; the white beside it, in line heights
PER_HAND, TOTAL = 400, 24000


def split(text):
    """Ids without spaces, and the word each belongs to."""
    w = clean.tidy(text).split()
    return clean.ids(" ".join(w), False), np.array([i for i, a in enumerate(w) for _ in a]), w


def cut(g, lp, y, of, words, w):
    x0, y0, x1, y1 = real.ink_box(g)
    h = max(1, y1 - y0)
    left = int(np.floor(x0 - 0.3 * h))
    step = (int(np.ceil(x1 + 0.3 * h)) - left) / w
    p = lay((lp.max(1, keepdims=True) - lp).astype(np.float32), y)
    pr = np.exp(lp)
    at, own = np.zeros(len(y)), np.zeros(len(y))
    for j, c in enumerate(y):
        t = np.flatnonzero(p == 2 * j + 1)
        q = pr[t, c] + 1e-9
        at[j] = left + ((t * q).sum() / q.sum() * 4 + 2) * step
        own[j] = q.max()
    I, lab, st, keep = ink(g)
    B = blobs(st, keep, h)
    if not B:
        return []
    X = np.array([[b[0], b[1]] for b in B], float)
    mine = [int(np.maximum(0, np.maximum(X[:, 0] - a, a - X[:, 1])).argmin()) for a in at]
    out = []
    for k, t in enumerate(words):
        js = np.flatnonzero(of == k)
        if np.median(own[js]) < MID or own[js].min() < LOW:
            continue
        a, b = min(mine[j] for j in js), max(mine[j] for j in js)
        # Ink nobody owns beside the word may be its own last stroke: no way to know, so white is needed up to the next owned ink.
        l, r = X[a, 0], X[a : b + 1, 1].max()
        if any(mine[j] >= a for j in range(js[0])) or any(mine[j] <= b for j in range(js[-1] + 1, len(y))):
            continue
        if a > 0 and l - X[:a, 1].max() < GAP * h or b + 1 < len(B) and X[b + 1 :, 0].min() - r < GAP * h:
            continue
        if l <= 0 or r >= g.shape[1] or not 0.2 * h * len(t) < r - l < 2.2 * h * len(t):
            continue
        m = np.isin(lab, [i for z in B[a : b + 1] for i in z[2]])
        u = np.flatnonzero(m.any(1))
        u, v = u[0], u[-1] + 1
        if u <= 0 or v >= g.shape[0] or v - u < 0.35 * h:
            continue
        z = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) * ((lab == 0) | m)
        s = TALL / h
        q = (I * z)[u - 1 : v + 1, int(l) - 1 : int(r) + 1]
        q = cv2.resize(q, (max(3, round(q.shape[1] * s)), max(3, round(q.shape[0] * s))), interpolation=cv2.INTER_AREA)
        out.append((t, q, round((u - 1 - y0) * s)))
    return out


def run(ckpt, seconds):
    if clean.SPLIT != "train":
        raise SystemExit("words come from training lines only")
    back = clean.held()
    V = {
        o["f"]: o
        for o in clean.rows("verdict.jsonl")
        if o["verdict"] != "drop" and o["k"] == "handwritten" and clean.Judge.hand(o) not in back
    }
    P, net, t0, hold, n, got = clean.pages(), reader(ckpt), time.time(), [], 0, 0
    done = {r["f"] for r in clean.rows("words.jsonl")}
    out = open(clean.OUT + "/words.jsonl", "a")

    def flush():
        nonlocal got
        hold.sort(key=lambda t: t[2].shape[1])
        for i in range(0, len(hold), 8):
            part = hold[i : i + 8]
            for (o, g, x), lp in zip(part, frames(net, [x for *_, x in part])):
                p, k = clean.place(o["f"])
                y, of, w = split(P[p][o.get("use", k)])
                c = cut(g, lp, y, of, w, x.shape[1]) if len(y) and len(y) == len(of) and room(y) <= len(lp) else []
                got += len(c)
                out.write(
                    json.dumps(
                        dict(
                            f=o["f"],
                            who=clean.Judge.hand(o),
                            words=[
                                dict(
                                    t=t,
                                    y=u,
                                    h=m.shape[0],
                                    m=base64.b64encode(
                                        zlib.compress((m * 255).clip(0, 255).astype(np.uint8).tobytes())
                                    ).decode(),
                                )
                                for t, m, u in c
                            ],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        out.flush()
        hold.clear()

    for r, g in real.load("train", ("handwritten",)):
        if r["f"] not in V or r["f"] in done:
            continue
        hold.append((V[r["f"]], g, (real.crop(g) * 255).astype(np.uint8)))
        n += 1
        if len(hold) == 64:
            flush()
        if time.time() - t0 > seconds or n + len(done & V.keys()) >= len(V):
            break
    flush()
    print(got, "words from", n, "lines in", round(time.time() - t0), "s")


def pack(name):
    n, A = collections.Counter(), []
    for r in clean.rows("words.jsonl"):
        for w in r["words"]:
            if n[r["who"]] < PER_HAND and len(A) < TOTAL:
                n[r["who"]] += 1
                A.append((r["who"], w, np.frombuffer(zlib.decompress(base64.b64decode(w["m"])), np.uint8)))
    at = np.cumsum([0] + [len(a) for *_, a in A])
    np.save(name + ".new.npy", np.concatenate([a for *_, a in A]))
    os.replace(name + ".new.npy", name + ".npy")  # a running drawer keeps the file it opened
    json.dump(
        [[who, w["t"], int(o), w["h"], len(a) // w["h"], w["y"]] for (who, w, a), o in zip(A, at)],
        open(name + ".tmp", "w"),
        ensure_ascii=False,
    )
    os.replace(name + ".tmp", name + ".json")
    print(
        len(A), "words,", len({w["t"] for _, w, _ in A}), "different,", len(n), "writers,", round(at[-1] / 1e6, 1), "MB"
    )


def sheet(name, path):
    from PIL import Image, ImageDraw, ImageFont

    J, B = json.load(open(name + ".json")), np.load(name + ".npy", mmap_mode="r")
    f = ImageFont.truetype("/usr/share/fonts/truetype/noto/NotoSansEthiopic-Regular.ttf", 15)
    im = Image.new("L", (1300, 1080), 255)
    d = ImageDraw.Draw(im)
    for i, k in enumerate(np.random.default_rng(3).permutation(len(J))[:72]):
        who, t, o, h, w, y = J[k]
        m = Image.fromarray(255 - np.array(B[o : o + h * w]).reshape(h, w))
        m.thumbnail((200, 58))
        x, z = i % 6 * 215 + 8, i // 6 * 90 + 4
        im.paste(m, (x, z))
        d.text((x, z + 60), t, 90, font=f)
    im.save(path)


if __name__ == "__main__":
    if sys.argv[1] == "cut":
        run(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
    elif sys.argv[1] == "pack":
        pack(sys.argv[2])
    else:
        sheet(sys.argv[2], sys.argv[3])
