"""Single letters cut out of real lines, by letter and by writer, for draw.py's Letters.

  python -m training.labels.letters cut READER.pt [SECONDS]     from the lines clean.py keeps    -> OUT/cuts.jsonl (goes on where it stopped)
  python -m training.labels.letters pack                        -> OUT/letters.npz (buf, off, wh, ch, who; masks are ink, 0-255)
  python -m training.labels.letters sheet OUT.png               what was cut, a row to a letter

The label laid over the line says about where each letter is; the ink says where it ends. A letter is taken
only when one patch of ink holds one letter and both its neighbours are where they should be. The reader need
not know the letter: a shape it finds strange, between two it is sure of, is the one worth having.
"""

import base64
import collections
import glob
import json
import os
import sys
import time
import zlib

import cv2
import numpy as np
from PIL import ImageFont

from training.labels import clean
from training.recogniser import real
from training.labels.align import frames, lay, reader, room

SURE, OTHER = 0.6, 0.5  # a neighbour's own chance at the least; and another letter's at the most
PER_HAND, PER_LETTER = 4, 400  # so no writer and no common letter fills the store


def eth(c):
    return 0x1200 <= ord(c) <= 0x135A


def wanted(c):
    o = ord(c)
    return 0x1200 <= o <= 0x135A or 0x1369 <= o <= 0x137C or 0x2D80 <= o <= 0x2DDF or c.isascii() and c.isalnum()


def ink(g):
    """The ink of a grey line, 0..1, and its patches: no specks, no ruled lines. As real.ink_box sees them."""
    if real.crop_line.__globals__["is_dark_line"](g, real.ink_box(g)):
        g = 255 - g
    bg = cv2.medianBlur(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 15)
    d = cv2.resize(bg, g.shape[::-1]).astype(np.float32) - g
    top = max(24.0, float(np.percentile(d, 99.5)))
    n, lab, st, _ = cv2.connectedComponentsWithStats((d > 0.35 * top).astype(np.uint8), connectivity=8)
    H, W = g.shape
    keep = [i for i in range(1, n) if st[i, 4] >= 4 and not (st[i, 2] > 0.3 * W and st[i, 3] < 0.3 * H)]
    return np.clip(d / top, 0, 1), lab, st, keep


def blobs(st, keep, h):
    """Patches that stand over one another are one letter's: [x0, x1, members], left to right."""
    out = []
    for i in sorted(keep, key=lambda i: -st[i, 2]):
        a, b = st[i, 0], st[i, 0] + st[i, 2]
        for o in out:
            if min(b, o[1]) - max(a, o[0]) > 0.5 * min(b - a, o[1] - o[0]):
                o[0], o[1] = min(a, o[0]), max(b, o[1])
                o[2].append(i)
                break
        else:
            out.append([a, b, [i]])
    return sorted(out)


def cut(g, lp, y, w):
    """[(place in the label, mask, x0, x1)] of the letters that can be had whole from line g, w pixels wide as a crop."""
    x0, y0, x1, y1 = real.ink_box(g)
    h = max(1, y1 - y0)
    left = int(np.floor(x0 - 0.3 * h))
    step = (int(np.ceil(x1 + 0.3 * h)) - left) / w  # crop_line's own rule, backwards
    p = lay((lp.max(1, keepdims=True) - lp).astype(np.float32), y)
    pr = np.exp(lp)
    at, own, other = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for j, c in enumerate(y):
        t = np.flatnonzero(p == 2 * j + 1)
        q = pr[t, c] + 1e-9
        at[j] = left + ((t * q).sum() / q.sum() * 4 + 2) * step
        own[j] = q.max()
        z = pr[max(0, t[0] - 1) : t[-1] + 2].copy()
        z[:, [0, c]] = 0
        other[j] = z.max()
    I, lab, st, keep = ink(g)
    B = blobs(st, keep, h)
    if not B:
        return []
    X = np.array([[b[0], b[1]] for b in B], float)
    near = 6 * step  # a spike may fall a frame outside its letter
    has = collections.defaultdict(list)
    lost = set()
    for j in range(len(y)):
        d = np.maximum(0, np.maximum(X[:, 0] - at[j], at[j] - X[:, 1]))
        k = int(d.argmin())
        if d[k] > near:
            lost.add(j)
        else:
            has[k].append(j)
    out = []
    for k, js in has.items():
        if len(js) != 1:
            continue  # two letters in one patch: they touch
        j = js[0]
        a, b, m = B[k]
        if not wanted(clean.CHARS[y[j] - 1]) or other[j] > OTHER:
            continue  # it is read, and as something else: a slip in the label, perhaps
        if any(not 0 <= i < len(y) for i in (j - 1, j + 1)):
            edge = [i for i in (j - 1, j + 1) if 0 <= i < len(y)]
        else:
            edge = [j - 1, j + 1]
        if not edge or any(own[i] < SURE or i in lost for i in edge):
            continue
        # An ownerless patch beside it is a piece of this letter or of the next: no way to know.
        if any(
            0 <= i < len(B)
            and i not in has
            and max(B[i][0] - b, a - B[i][1]) < 0.35 * h
            and st[B[i][2], 4].sum() > 0.01 * h * h
            for i in (k - 1, k + 1)
        ):
            continue
        if any(0 <= i < len(B) and min(b, B[i][1]) - max(a, B[i][0]) > 0.25 * (b - a) for i in (k - 1, k + 1)):
            continue  # leans over its neighbour
        t, e = st[m, 1].min(), (st[m, 1] + st[m, 3]).max()
        if (
            not (0.45 * h < e - t < 1.7 * h and 0.12 * h < b - a < 2.2 * h)
            or t <= 0
            or e >= g.shape[0]
            or a <= 0
            or b >= g.shape[1]
        ):
            continue
        mine = cv2.dilate(np.isin(lab, m).astype(np.uint8), np.ones((3, 3), np.uint8)) * ((lab == 0) | np.isin(lab, m))
        a, b, t, e = a - 1, b + 1, t - 1, e + 1
        out.append((j, (I * mine)[t:e, a:b], int(a), int(b), float(own[j])))
    return out


def run(ckpt, seconds):
    if clean.SPLIT != "train":
        raise SystemExit("letters come from training lines only")
    V = {o["f"]: o for o in clean.rows("verdict.jsonl") if o["verdict"] != "drop" and o["k"] == "handwritten"}
    P, net, t0 = clean.pages(), reader(ckpt), time.time()
    done, got, n, hold = {r["f"] for r in clean.rows("cuts.jsonl")}, 0, 0, []
    out = open(f"{clean.OUT}/cuts.jsonl", "a")

    def flush():
        nonlocal got
        hold.sort(key=lambda t: t[2].shape[1])
        for i in range(0, len(hold), 8):
            part = hold[i : i + 8]
            for (o, g, x), lp in zip(part, frames(net, [x for *_, x in part])):
                p, k = clean.place(o["f"])
                y = clean.ids(P[p][o.get("use", k)], False)
                c = cut(g, lp, y, x.shape[1]) if len(y) and room(y) <= len(lp) else []
                got += len(c)
                out.write(
                    json.dumps(
                        dict(
                            f=o["f"],
                            use=o.get("use"),
                            who=clean.Judge.hand(o),
                            n=len(y),
                            cuts=[
                                dict(
                                    j=j,
                                    c=clean.CHARS[y[j] - 1],
                                    x0=a,
                                    x1=b,
                                    p=round(v, 3),
                                    h=m.shape[0],
                                    m=base64.b64encode(zlib.compress((m * 255).astype(np.uint8).tobytes())).decode(),
                                )
                                for j, m, a, b, v in c
                            ],
                        ),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        out.flush()
        hold.clear()

    for r, g in real.load(clean.SPLIT, ("handwritten",)):
        if r["f"] not in V or r["f"] in done:
            continue
        hold.append((V[r["f"]], g, (real.crop(g) * 255).astype(np.uint8)))
        n += 1
        if len(hold) == 64:
            flush()
        if time.time() - t0 > seconds:
            break
    flush()
    print(got, "letters from", n, "lines in", round(time.time() - t0), "s")


def printed(c, f=ImageFont.truetype(glob.glob("/usr/share/fonts/truetype/noto/NotoSansEthiopic-Regular.ttf")[0], 64)):
    """Width over height of the printed letter."""
    a, b, x, y = f.getbbox(c)
    return max(1, x - a) / max(1, y - b)


def chosen():
    """The cuts worth keeping: {letter: [(writer, mask)]}. A shape far wider or narrower than its fellows, or than print
    where it has few, is a bad cut: half a letter, or one and a half."""
    D, back = collections.defaultdict(list), clean.held()
    now = {
        (o["f"], o.get("use")) for o in clean.rows("verdict.jsonl") if o["verdict"] != "drop"
    }  # verdicts move as more lines arrive
    for r in clean.rows("cuts.jsonl"):
        if r["who"] in back or (r["f"], r["use"]) not in now:
            continue  # the writers kept for validation lend no letters either
        for c in r["cuts"]:
            m = np.frombuffer(zlib.decompress(base64.b64decode(c["m"])), np.uint8).reshape(c["h"], -1)
            D[c["c"]].append((r["who"], m, c["p"]))
    rng, out = np.random.default_rng(0), {}
    for c, v in sorted(D.items()):
        s = np.array([m.shape[1] / m.shape[0] for _, m, _ in v])
        mid = np.median(s) if len(v) > 5 or not eth(c) else printed(c)
        v = [t for t, q in zip(v, s) if mid / 1.9 < q < mid * 1.9]
        n, keep = collections.Counter(), []
        for i in rng.permutation(len(v)):
            if n[v[i][0]] < PER_HAND and len(keep) < PER_LETTER:
                n[v[i][0]] += 1
                keep.append(v[i])
        out[c] = keep
    return out


def pack():
    D = chosen()
    who = {w: i for i, w in enumerate(sorted({w for v in D.values() for w, *_ in v}))}
    A = [(ord(c), who[w], m) for c, v in D.items() for w, m, _ in v]
    size = np.array([m.size for *_, m in A], np.int64)
    out = f"{clean.ALL}/letters.npz"
    np.savez_compressed(
        out + ".new.npz",
        buf=np.concatenate([m.ravel() for *_, m in A]),
        off=np.concatenate(([0], np.cumsum(size)[:-1])),
        wh=np.array([m.shape[::-1] for *_, m in A], np.int32),
        ch=np.array([c for c, *_ in A], np.int32),
        who=np.array([w for _, w, _ in A], np.int32),
    )
    os.replace(out + ".new.npz", out)  # a running drawer keeps the file it opened
    print(
        len(A),
        "letters,",
        len(D),
        "different,",
        len(who),
        "writers,",
        round(os.path.getsize(out) / 1e6, 1),
        "MB",
    )


def sheet(path):
    D = sorted(chosen().items(), key=lambda t: -len(t[1]))[:26]
    im = np.full((len(D) * 40, 1000), 255, np.uint8)
    for i, (_, v) in enumerate(D):
        x = 4
        for _, m, _ in v[:26]:
            m = cv2.resize(m, None, fx=32 / m.shape[0], fy=32 / m.shape[0])
            if x + m.shape[1] > 996:
                break
            im[i * 40 + 4 : i * 40 + 36, x : x + m.shape[1]] = 255 - m
            x += m.shape[1] + 8
    cv2.imwrite(path, im)
    print(" ".join(c for c, _ in D))


if __name__ == "__main__":
    if sys.argv[1] == "cut":
        run(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
    elif sys.argv[1] == "pack":
        pack()
    else:
        sheet(sys.argv[2])
