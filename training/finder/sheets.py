"""Flat papers for the line finder, set quickly from words drawn once: what is on them, and where every line is.

  python -m training.finder.sheets words N          a part of the word store (N from 100: other languages) -> work/words-N.npz; then: sheets.py words join
  python -m training.finder.sheets papers N         some of pages.py's own papers kept as layers for training -> work/papers/ (goes on where it stopped)
  python -m training.finder.sheets show OUT.png SET [KIND...]

The finder never reads, so a word may stand on many papers; the layouts are what must not repeat. A line is a run of words with no
gap wider than Indra's label rule (order: 1 line height is still one line, over 2.5 never is; between them nobody is taught).
Kinds in TRAIN are for training, VAL is seen only when a checkpoint is chosen, UNSEEN only in the final test, as are pages.py's own
bank slips, receipts and driving licences. All texts are invented and every paper says SPECIMEN.
"""

import glob
import json
import os
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

from training.config import FINDER as D

EMW, K = 40, 13  # the store's letter size; points along a line
SETS = {"train": 0, "val": 1, "test": 2}
KINDS = "dense columns notebook norules grid tiny heads boxes dots between mixed card".split()
TRAIN, VAL, UNSEEN = KINDS, KINDS + ["minutes"], ["exam", "poster", "envelope"]
OLD_TRAIN, OLD_UNSEEN = "form idcard trade letter table".split(), "bank receipt driving".split()  # pages.py's kinds


# ---- words
def words(n):
    """Faces and hands with some forty words each, in separate stores for training, choosing and testing. n from 100: other languages."""
    out, r = [], random.Random(400 + n)
    if n >= 100:
        import re
        from training.recogniser.others import HELD, Others, texts

        O = Others.__new__(Others)
        O.r, O.cache, O.by = r, {}, {}
        tx = texts()
        for f in glob.glob("/usr/share/fonts/**/*.[ot]t[fc]", recursive=True):
            if re.search("Ethiopic|Emoji|Symbol|Math|Dingbat|Bitmap|Adobe", f):
                continue
            m = re.search(r"Noto(?:Sans|Serif|Naskh|Nastaliq|Kufi)([A-Z][a-zA-Z]*?)(?:UI)?-", os.path.basename(f))
            O.by.setdefault(m.group(1).upper() if m else "", []).append(f)
        jobs = [("other", 0)] * 12 + [("other", 1)] * 3 + [("other", 2)] * 3
    else:
        from training.finder.pages import Face, Gen

        G = Gen(400 + n)
        G.T.free = True
        jobs = [("print", 0)] * 5 + [("hand", 0)] * 6 + [("print", 1), ("hand", 1), ("print", 2), ("hand", 2)]
    for kind, s in jobs:
        W = []
        if kind == "other":
            from PIL import Image, ImageDraw

            l = r.choice(
                sorted(x for x in tx if x not in ("am", "ti", "gez", "byn", "tig", "wal") and (x in HELD) == (s > 0))
            )
            font, end = None, time.time() + 3
            for _ in range(160):
                if time.time() > end:
                    break
                w = r.choice(tx[l]).split()
                i = r.randrange(len(w))
                t = " ".join(w[i : i + r.randint(1, 3)])
                if len(t) < 2 or any(0x1200 <= ord(c) <= 0x139F for c in t):
                    continue
                f = font or O.font(t)  # the first one that has its letters stays this face's font
                if f is None or any(bytes(f.getmask(c)) == O.cache[f.path][1] for c in set(t) if c != " "):
                    continue
                font = f
                x0, y0, x1, y1 = f.getbbox(t, anchor="ls")
                if not 4 < x1 - x0 < 900 or y1 - y0 < 4:
                    continue
                im = Image.new("L", (x1 - x0 + 8, 220))
                ImageDraw.Draw(im).text((4 - x0, 140), t, 255, font=f, anchor="ls")
                W.append((np.asarray(im, np.float32) / 255, 140, t))
                if len(W) > 45:
                    break
        else:
            f = Face(G.F, G.L, r, hand=kind == "hand", bold=kind == "print" and r.random() < 0.25)
            l = "am"
            for i in range(46):
                t = (
                    r.choice(G.T.latin).title()
                    if i % 9 == 7
                    else G.dig(r.randint(1, 7))
                    if i % 9 == 8
                    else (G.T.prose(1, 1).split() or ["ናሙና"])[0]
                )
                t = G.T.clean(t)
                a = f.draw(t, G.rng) if t else None
                if a is not None:
                    W.append((a, 128, t))
        if len(W) < 12:
            continue
        out.append(dict(kind=kind, set=s, lang=l, words=[]))
        for a, base, t in W:
            xs, ys = np.nonzero(a.max(0) > 0.3)[0], np.nonzero(a.max(1) > 0.3)[0]
            if len(xs) < 3 or len(ys) < 3:
                continue
            a = a[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
            q = cv2.resize(a, None, fx=EMW / 64, fy=EMW / 64, interpolation=cv2.INTER_AREA)
            if min(q.shape) > 1:
                out[-1]["words"].append(
                    ((q * 255).astype(np.uint8), (ys[0] - base) * EMW / 64, len(t.replace(" ", "")))
                )
    F = [f for f in out if len(f["words"]) > 8]
    A = [w for f in F for w in f["words"]]
    np.savez_compressed(
        f"{D}/words-{n}.npz",
        px=np.concatenate([w[0].ravel() for w in A]),
        size=np.int32([w[0].shape for w in A]),
        top=np.float32([w[1] for w in A]),
        n=np.int32([w[2] for w in A]),
        face=np.repeat(np.arange(len(F)), [len(f["words"]) for f in F]),
        kind=np.array([f["kind"] for f in F]),
        set=np.int32([f["set"] for f in F]),
        lang=np.array([f["lang"] for f in F]),
    )
    print(n, len(F), "faces", len(A), "words", sorted({f["lang"] for f in F}))


def join():
    Z = [np.load(f) for f in sorted(glob.glob(f"{D}/words-*.npz"))]
    o = 0
    face = []
    for z in Z:
        face.append(z["face"] + o)
        o += len(z["kind"])
    np.save(D + "/.words.npy", np.concatenate([z["px"] for z in Z]))
    os.replace(D + "/.words.npy", D + "/words.npy")  # opened as a map: the workers share it
    np.savez(
        D + "/words.idx.npz",
        face=np.concatenate(face),
        **{k: np.concatenate([z[k] for z in Z]) for k in ("size", "top", "n", "kind", "set", "lang")},
    )
    print(
        o,
        "faces",
        {k: int(sum((z["kind"] == k).sum() for z in Z)) for k in ("print", "hand", "other")},
        os.path.getsize(D + "/words.npy") / 1e6,
        "MB",
    )


class Store:
    def __init__(self, s):
        self.px = np.load(D + "/words.npy", mmap_mode="r")
        z = np.load(D + "/words.idx.npz")
        size = z["size"]
        at = np.concatenate(([0], np.cumsum(size.prod(1).astype(np.int64))))
        face = z["face"]
        self.f = {"print": [], "hand": [], "other": []}
        for i in np.flatnonzero(z["set"] == SETS[s]):
            j = np.flatnonzero(face == i)
            self.f[str(z["kind"][i])].append(
                [(int(at[q]), *map(int, size[q]), float(z["top"][q]), int(z["n"][q])) for q in j]
            )


# ---- papers
class Sheet:
    def __init__(self, S, r, w, h, other=False):
        self.S, self.r, self.w, self.h, self.other = S, r, w, h, other
        self.print, self.hand, self.art = (np.zeros((h, w), np.uint8) for _ in range(3))
        self.lines, self.marks, self.row = [], [], 0
        pick = lambda k: r.choice(S.f[k])
        self.body, self.head = (pick("other" if other else "print") for _ in range(2))
        self.pen, self.pen2 = pick("other" if other else "hand"), pick("other" if other else "hand")
        self.by = {id(self.pen): "hand", id(self.pen2): "hand"} if not other else {}
        self.grey = r.uniform(90, 215)
        self.fill = r.choice(["rule", "dots", "dashes"])
        self.fat = r.choice([1, 1, 2, 2, 3])

    def say(self, x, y, size, n=None, width=None, face=None, align="l", slope=0.0, short=None, cell=False):
        """n words, or as many as fill a width, with the baseline at y. Returns the right edge."""
        r = self.r
        face = face or self.body
        by = self.by.get(id(face), "print")
        k = size / EMW
        gap = size * r.uniform(0.22, 0.5 if by == "hand" else 0.36)
        W, tot = [], 0.0
        pool = [w for w in face if w[4] <= short] or [min(face, key=lambda w: w[2])] if short else face
        while (n is None or len(W) < n) and len(W) < 60:
            w = r.choice(pool)
            if width is not None and tot + w[2] * k > width:
                w = min((r.choice(pool) for _ in range(6)), key=lambda q: q[2])
                if tot + w[2] * k > width:
                    break
            W.append(w)
            tot += w[2] * k + gap
        if not W:
            return x
        tot -= gap
        x = x - (tot / 2 if align == "c" else tot if align == "r" else 0)
        self.row += 1
        L = self.hand if by == "hand" else self.print
        x0, up, dn, chars = x, 9e9, -9e9, 0
        for at, hh, ww, top, nc in W:
            a = np.asarray(self.S.px[at : at + hh * ww]).reshape(hh, ww)
            hw, wh = max(2, round(hh * k)), max(2, round(ww * k))
            a = cv2.resize(a, (wh, hw), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
            dy = r.gauss(0, 0.035) * size if by == "hand" else 0.0
            cx = x + wh / 2
            Y = y + slope * (cx - x0) + dy + top * k
            xa, ya = int(round(x)), int(round(Y))
            X0, Y0, X1, Y1 = max(0, xa), max(0, ya), min(self.w, xa + wh), min(self.h, ya + hw)
            if X1 - X0 > 2 and Y1 - Y0 > 2:
                np.maximum(L[Y0:Y1, X0:X1], a[Y0 - ya : Y1 - ya, X0 - xa : X1 - xa], out=L[Y0:Y1, X0:X1])
            v = ya - slope * (cx - x0) - y
            up, dn = min(up, v), max(dn, v + hw)
            x += wh + gap
            chars += nc
        x1 = x - gap
        t = np.linspace(0, 1, K)
        X = x0 + (x1 - x0) * t
        B = y + slope * (X - x0)
        if x1 - x0 > 3 and dn - up > 3:
            self.lines.append(
                dict(
                    top=np.stack([X, B + up], 1),
                    bot=np.stack([X, B + dn], 1),
                    by=by,
                    row=self.row,
                    n=chars,
                    cell=cell,
                    other=self.other,
                )
            )
        return x1

    def para(self, x, y, size, width, n, lead=1.5, face=None, indent=0, slope=0.0):
        for i in range(n):
            if y > self.h - size:
                break
            last = i == n - 1
            self.say(
                x + (indent if i == 0 else 0),
                y,
                size,
                width=(width - (indent if i == 0 else 0)) * (self.r.uniform(0.2, 0.9) if last else 1),
                face=face,
                slope=slope,
            )
            y += size * lead
        return y

    def rule(self, x0, x1, y, t=None, kind=None, tone=None):
        v, t, kind = tone or self.grey, t or self.fat, kind or self.fill
        if kind == "rule":
            cv2.line(self.art, (int(x0), int(y)), (int(x1), int(y)), v, t)
        elif kind == "dots":
            [cv2.circle(self.art, (x, int(y)), 1, v, -1) for x in range(int(x0), int(x1), 7)]
        else:
            [cv2.line(self.art, (x, int(y)), (x + 6, int(y)), v, t) for x in range(int(x0), int(x1) - 6, 11)]

    def up(self, x, y0, y1, t=None, tone=None):
        cv2.line(self.art, (int(x), int(y0)), (int(x), int(y1)), tone or self.grey, t or self.fat)

    def box(self, x0, y0, x1, y1, t=None):
        cv2.rectangle(self.art, (int(x0), int(y0)), (int(x1), int(y1)), self.grey, t or self.fat)

    def mark(self, k, *b):
        self.marks.append(dict(kind=k, box=[float(v) for v in b]))

    def photo(self, x, y, w, h):
        x, y, w, h = map(int, (x, y, w, h))
        X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        g = 70 + 30 * Y
        g[((X / 0.75) ** 2 + ((Y - 1.05) / 0.75) ** 2) < 1] = 170
        g[((X / 0.42) ** 2 + ((Y + 0.15) / 0.5) ** 2) < 1] = 120
        g = cv2.GaussianBlur(
            (g + np.random.default_rng(self.r.randrange(1 << 30)).normal(0, 12, (h, w))).astype(np.float32), (0, 0), 2
        )
        q = self.art[y : y + h, x : x + w]
        q[:] = g[: q.shape[0], : q.shape[1]].clip(0, 255)
        self.box(x, y, x + w, y + h)
        self.mark("photo", x, y, x + w, y + h)

    def seal(self, x, y, s, v=None):
        """A round office stamp: rings, and strokes round the edge that stand for its words."""
        r = self.r
        m = np.zeros_like(self.art)
        v = v or r.uniform(70, 150)
        c = (int(x), int(y))
        for k in (1, 0.93, 0.55):
            cv2.circle(m, c, max(2, int(s * k)), v, r.choice([1, 2]), cv2.LINE_AA)
        for a in np.arange(0, 6.28, 0.17):
            q = (int(x + s * 0.74 * np.cos(a)), int(y + s * 0.74 * np.sin(a)))
            cv2.ellipse(
                m,
                q,
                (max(1, int(s * 0.05)), max(1, int(s * 0.1))),
                np.degrees(a) + 90,
                0,
                r.randint(120, 360),
                v,
                1,
                cv2.LINE_AA,
            )
        if r.random() < 0.5:
            cv2.line(m, (int(x - s * 0.5), int(y)), (int(x + s * 0.5), int(y)), v, 2)
        np.maximum(self.art, m, out=self.art)
        self.mark("stamp", x - s, y - s, x + s, y + s)

    def sign(self, x, y, w, h):
        r = self.r
        t = np.linspace(0, 1, 90)
        k = [r.uniform(2, 9) for _ in range(3)]
        p = np.stack(
            [
                x + w * (0.8 * t + 0.1 * np.sin(t * k[0] * 6) + 0.05),
                y - h * (0.4 + 0.35 * np.sin(t * k[1] * 6 + 1) * (1 - t) + 0.15 * np.cos(t * k[2] * 7)),
            ],
            1,
        )
        cv2.polylines(self.art, [np.int32(p)], False, r.uniform(120, 210), r.choice([1, 2, 3]), cv2.LINE_AA)
        self.mark("signature", p[:, 0].min() - 3, p[:, 1].min() - 3, p[:, 0].max() + 3, p[:, 1].max() + 3)

    def over(self):
        """Stamps and signatures where they really land: on the words."""
        r = self.r
        for _ in range(r.choice([0, 0, 1, 1, 2, 3])):
            l = r.choice(self.lines)
            x, y = l["top"][r.randrange(K)] if len(self.lines) else (self.w / 2, self.h / 2)
            s = r.uniform(0.05, 0.12) * min(self.w, self.h)
            if r.random() < 0.6:
                self.seal(x, y, s, r.uniform(60, 170))
            else:
                self.sign(x - s, y + s * 0.5, s * r.uniform(1.5, 4), s)

    def specimen(self):
        h = max(12, self.w // 85)
        cv2.putText(
            self.art, "SPECIMEN", (self.w - 9 * h, self.h - 6), cv2.FONT_HERSHEY_SIMPLEX, h / 24, 150, 1, cv2.LINE_AA
        )
        self.mark("specimen", self.w - 9 * h - 2, self.h - 8 - h, self.w, self.h)


class Maker:
    def __init__(self, s, seed):
        self.S, self.r = Store(s), random.Random(seed)

    def paper(self, w=1131, h=1600, other=None):
        r = self.r
        return Sheet(self.S, r, int(w), int(h), bool(other))

    def head(self, p, y, s, n=2):
        for i in range(n):
            p.say(p.w / 2, y, s * self.r.uniform(1, 1.7), width=p.w * self.r.uniform(0.3, 0.8), face=p.head, align="c")
            y += s * 2.1
        return y

    def make(self, kind, other=False):
        p = getattr(self, kind)(other)
        p.kind = kind
        if self.r.random() < 0.5:
            p.over()
        p.specimen()
        return p

    def dense(self, o):
        p, r = self.paper(other=o), self.r
        s = r.uniform(17, 24)
        m = r.uniform(50, 110)
        f = p.body if r.random() < 0.6 else p.pen
        y = self.head(p, 70, s, r.choice([0, 1, 2])) + s
        lead = r.uniform(1.2, 1.5)
        while y < p.h - 60:
            y = p.para(m, y, s, p.w - 2 * m, r.randint(3, 12), lead, f, r.choice([0, 0, 40])) + s * r.uniform(0, 1.2)
        return p

    def columns(self, o):
        p, r = self.paper(other=o), self.r
        s = r.uniform(14, 21)
        y0 = self.head(p, 70, s * 1.6, r.choice([1, 2])) + s
        c = r.choice([2, 2, 3])
        g = r.uniform(1.6, 3) * s
        w = (p.w - 90 - g * (c - 1)) / c
        for i in range(c):
            x, y = 45 + i * (w + g), y0 + r.choice([0, 0, r.uniform(0, 30)])
            while y < p.h - 60:
                if r.random() < 0.3:
                    p.say(x, y, s * 1.25, width=w * 0.9, face=p.head)
                    y += s * 2
                if r.random() < 0.12:
                    q = min(r.uniform(90, 200), p.h - 70 - y)
                    q > 50 and p.photo(x, y - s, w, q)
                    y += q + s
                y = p.para(x, y, s, w, r.randint(3, 10), 1.35, None, r.choice([0, 20])) + s * 0.7
            if i and r.random() < 0.3:
                p.up(x - g / 2, y0 - s, p.h - 60)
        return p

    def notebook(self, o):
        r = self.r
        p = self.paper(r.choice([1131, 900]), r.choice([1600, 1250]), o)
        s = r.uniform(26, 44)
        lead = s * r.uniform(1.05, 1.5)
        m = r.uniform(70, 170)
        y, tone = r.uniform(60, 120), r.uniform(35, 120)
        for i in range(int(p.h / lead) + 1):
            p.rule(0, p.w, y + i * lead + 4, 1, "rule", tone)
        if r.random() < 0.3:
            [p.up(x, 0, p.h, 1, tone) for x in np.arange(0, p.w, lead)]  # squared paper
        if r.random() < 0.6:
            p.up(m - 14, 0, p.h, 2, tone + 20)
        i = 0
        while y + i * lead < p.h - 30:
            k = r.random()
            if k < 0.08:
                i += 1
                continue
            p.say(
                m + r.gauss(0, 5) + (r.uniform(20, 120) if k > 0.85 else 0),
                y + i * lead + r.gauss(0, 2),
                s * r.uniform(0.92, 1.08),
                width=(p.w - m - r.uniform(15, 60)) * (r.uniform(0.2, 1) if r.random() < 0.25 else 1),
                face=p.pen,
                slope=r.gauss(0, 0.006),
            )
            i += 1
        return p

    def cols(self, w, n):
        c = np.array([self.r.uniform(0.5, 2.2) for _ in range(n)])
        return np.concatenate(([0], np.cumsum(c / c.sum() * w)))

    def rows(self, p, x, y, X, n, rh, s, f, walls, fill=0.9):
        r = self.r
        al = [r.choice("llrc") for _ in X[1:]]
        for k in range(n + 1):
            walls and p.rule(x, x + X[-1], y + k * rh, None, "rule")
        if walls:
            [p.up(x + v, y, y + n * rh) for v in X]
        for k in range(n):
            for i in range(len(X) - 1):
                a, b = x + X[i] + s * 0.35, x + X[i + 1] - s * 0.35
                if r.random() < fill and b - a > s:
                    q = f if i or r.random() < 0.5 else p.body
                    al_ = al[i]
                    p.say(
                        {"l": a, "r": b, "c": (a + b) / 2}[al_],
                        y + (k + 1) * rh - rh * 0.3 + r.gauss(0, 1.5) * (q is p.pen),
                        s * (1.15 if q is p.pen else 1),
                        r.randint(1, 4),
                        (b - a) * r.uniform(0.5, 1),
                        q,
                        al_,
                        short=r.choice([None, 3, 6]),
                        cell=True,
                    )
        return y + n * rh

    def norules(self, o):
        r = self.r
        w = r.choice([1131, 1131, 1600])
        p = self.paper(w, 1131 if w == 1600 else 1600, o)
        s = r.uniform(16, 25)
        y = self.head(p, 70, s) + s
        f = r.choice([p.body, p.body, p.pen])
        while y < p.h - 160:
            X = self.cols(p.w - 120, r.randint(3, 7))
            y = (
                self.rows(
                    p,
                    60,
                    y,
                    X,
                    min(r.randint(5, 22), int((p.h - 70 - y) / (s * 1.7))),
                    s * r.uniform(1.5, 2.1),
                    s,
                    f,
                    False,
                    0.88,
                )
                + s * 2
            )
            y = p.para(60, y, s, p.w - 120, r.randint(0, 4)) + s
        return p

    def grid(self, o):
        r = self.r
        w = r.choice([1131, 1131, 1600])
        p = self.paper(w, 1131 if w == 1600 else 1600, o)
        s = r.uniform(15, 26)
        y = self.head(p, 70, s) + s
        f = r.choice([p.body, p.pen, p.pen])
        while y < p.h - 160:
            X = self.cols(p.w - 120, r.randint(3, 8))
            y = (
                self.rows(
                    p,
                    60,
                    y,
                    X,
                    min(r.randint(4, 24), int((p.h - 70 - y) / (s * 1.9))),
                    s * r.uniform(1.45, 2.1),
                    s,
                    f,
                    True,
                    r.choice([0.4, 0.8, 0.95]),
                )
                + s * 2.4
            )
            y = p.para(60, y, s, p.w - 120, r.randint(0, 3)) + s
        return p

    def tiny(self, o):
        p, r = self.paper(other=o), self.r
        s = r.uniform(9.5, 13.5)
        y = self.head(p, 60, s * 1.6, 1) + s
        c = r.choice([1, 1, 2])
        w = (p.w - 80 - 30 * (c - 1)) / c
        for i in range(c):
            y1 = y
            while y1 < p.h - 50:
                y1 = p.para(40 + i * (w + 30), y1, s, w, r.randint(3, 12), r.uniform(1.3, 1.6)) + s
        return p

    def heads(self, o):
        p, r = self.paper(other=o), self.r
        y = r.uniform(110, 170)
        while y < p.h - 100:
            s = r.uniform(46, 104)
            p.say(
                p.w / 2 if (c := r.random() < 0.6) else 60, y, s, width=p.w * 0.86, face=p.head, align="c" if c else "l"
            )
            y += s * r.uniform(0.5, 1)
            b = r.uniform(17, 28)
            y = p.para(70, y + b, b, p.w - 140, r.randint(1, 8), 1.45) + r.uniform(60, 130)
        return p

    def blank(self, p, x, y, x1, s, fill=0.85, boxed=False):
        """A question and the place for its answer."""
        r = self.r
        e = p.say(x, y, s, r.randint(1, 3), (x1 - x) * 0.55)
        g = r.uniform(0.3, 1.2) * s
        if r.random() < 0.25:
            p.say(x, y + s * 0.95, s * 0.72, r.randint(1, 2), (x1 - x) * 0.5)
        a = e + g
        if x1 - a < s:
            return
        if boxed:
            p.box(a, y - s * 1.35, x1, y + s * 0.55)
            a += s * 0.4
        else:
            p.rule(a - g * 0.5, x1, y + s * 0.15)
        if r.random() < fill:
            p.say(
                a + r.uniform(0, 0.15) * (x1 - a),
                y - r.gauss(1, 3),
                s * r.uniform(1.05, 1.6),
                r.randint(1, 5),
                (x1 - a) * 0.95,
                p.pen,
                slope=r.gauss(0, 0.008),
            )

    def comb(self, p, x, y, n, c):
        """One letter to a box: one line of truth."""
        r = self.r
        a = len(p.lines)
        [p.box(x + i * c, y - c * 0.8, x + (i + 1) * c, y + c * 0.2, 1) for i in range(n)]
        for i in range(n - r.choice([0, 0, 2])):
            p.say(x + (i + 0.5) * c, y, c * 0.7, 1, c * 0.8, p.pen, "c", short=1)
        q = p.lines[a:]
        del p.lines[a:]
        if q:
            t, b = np.concatenate([l["top"] for l in q]), np.concatenate([l["bot"] for l in q])
            X = np.linspace(t[:, 0].min(), t[:, 0].max(), K)
            p.lines.append(
                {
                    **q[0],
                    "top": np.stack([X, np.full(K, t[:, 1].min())], 1),
                    "bot": np.stack([X, np.full(K, b[:, 1].max())], 1),
                    "n": len(q),
                    "cell": True,
                    "comb": c,
                }
            )

    def questions(self, o, boxed):
        r = self.r
        p = self.paper(r.choice([1131, 1131, 1500]), r.choice([1600, 1100]), o)
        s = r.uniform(16, 25)
        y = self.head(p, 70, s, r.choice([1, 2, 3])) + s
        if r.random() < 0.4:
            p.photo(p.w - 210, y, 150, 190)
        while y < p.h - 70:
            k = r.random()
            R = p.w - 60 if y > 420 else p.w - 240
            if k < 0.08:
                y = p.para(60, y, s * 0.9, p.w - 120, r.randint(1, 4)) + s
                continue
            if k < 0.16 and R > 500:
                p.say(60, y, s, 2, 250)
                self.comb(p, 360, y, min(r.randint(5, 14), int((R - 360) / (s * 1.6))), s * r.uniform(1.4, 1.8))
                y += s * 2.6
                continue
            if k < 0.24:
                x = 60
                for _ in range(r.randint(2, 4)):
                    if x > R - 200:
                        break
                    x = p.say(x, y, s, r.randint(1, 2), 180) + 10
                    p.box(x, y - s * 0.9, x + s, y + s * 0.1, 1)
                    p.mark("tick", x - 1, y - s, x + s + 6, y + s * 0.2)
                    if r.random() < 0.4:
                        cv2.polylines(
                            p.art,
                            [np.int32([[x, y - s * 0.4], [x + s * 0.4, y], [x + s + 5, y - s]])],
                            False,
                            200,
                            2,
                            cv2.LINE_AA,
                        )
                    x += s * 2.2
                y += s * 2.3
                continue
            n = r.choice([1, 1, 2, 2, 3])
            w = (R - 60) / n
            [self.blank(p, 60 + i * w, y, 60 + (i + 1) * w - s, s, boxed=boxed) for i in range(n)]
            y += s * r.uniform(1.9, 2.9)
        return p

    def boxes(self, o):
        return self.questions(o, True)

    def dots(self, o):
        return self.questions(o, False)

    def between(self, o):
        """Print with a pen between its lines, in its margin and across it."""
        p, r = self.paper(other=o), self.r
        s = r.uniform(17, 23)
        m = 130
        y = self.head(p, 70, s, 1) + s
        lead = s * r.uniform(1.9, 2.8)
        while y < p.h - 60:
            p.say(m, y, s, width=(p.w - m - 90) * r.choice([1, 1, 0.6]))
            if r.random() < 0.4:
                q = r.uniform(0.8, 1.15) * s
                a = r.uniform(m, p.w * 0.6)
                p.say(a, y + lead * 0.5 + q * 0.15, q, r.randint(1, 6), p.w - 60 - a, p.pen, slope=r.gauss(0, 0.012))
            if r.random() < 0.05:
                cv2.line(p.art, (int(m), int(y - s * 0.3)), (int(m + 400), int(y - s * 0.3)), 190, 2)
            if r.random() < 0.06:
                p.say(12, y, s * 1.1, 1, m - 20, p.pen)
            y += lead
        return p

    def mixed(self, o):
        """Two languages side by side or line under line."""
        p, r = self.paper(other=o), self.r
        s = r.uniform(17, 25)
        y = self.head(p, 70, s) + s
        lat = r.choice(self.S.f["other"]) if not o else r.choice(self.S.f["print"])
        side = r.random() < 0.5
        while y < p.h - 60:
            n = r.randint(1, 6)
            if side:
                w = p.w / 2 - 75
                a = p.para(50, y, s, w, n)
                b = p.para(p.w / 2 + 25, y, s * 0.95, w, n, 1.55, lat)
                y = max(a, b) + s
            else:
                y = p.para(70, y, s, p.w - 140, n)
                y = p.para(70, y, s * 0.9, p.w - 140, n, 1.4, lat) + s
        return p

    def card(self, o):
        p, r = self.paper(1100, 700, o), self.r
        s = r.uniform(17, 26)
        y = self.head(p, 45, s, 2) + 14
        p.box(6, 6, 1093, 693)
        p.photo(34, y, 190, 240)
        y += s
        while y < 660:
            x = 262 if y < 560 else 40
            self.blank(p, x, y, r.choice([1060, 760, 1060]), s) if r.random() < 0.8 else p.say(
                x, y, s, r.randint(2, 5), 700
            )
            y += s * r.uniform(1.7, 2.2)
        return p

    # ---- for choosing a checkpoint only
    def minutes(self, o):
        """A numbered record: who was there on the left, what was said on the right, by hand."""
        p, r = self.paper(other=o), self.r
        s = r.uniform(24, 32)
        y = self.head(p, 80, s, 2) + s
        p.up(300, y - s, p.h - 80)
        while y < p.h - 120:
            p.say(50, y, s, 1, 230, p.pen)
            y = p.para(330, y, s, p.w - 390, r.randint(1, 5), 1.35, p.pen, slope=r.gauss(0, 0.005)) + s
        return p

    # ---- for the final test only
    def exam(self, o):
        """Questions with four short answers beside each other, in two halves with a line between."""
        p, r = self.paper(other=o), self.r
        s = r.uniform(17, 21)
        y0 = self.head(p, 70, s, 2) + s
        p.up(p.w / 2, y0 - s, p.h - 60)
        for c in (0, 1):
            x, w, y = 45 + c * (p.w / 2 - 10), p.w / 2 - 80, y0
            while y < p.h - 150:
                y = p.para(x, y, s, w, r.randint(1, 3), 1.4)
                for i in range(4):
                    p.say(x + (i % 2) * w / 2 + 14, y + (i // 2) * s * 1.6, s, r.randint(1, 2), w / 2 - 40, short=8)
                if r.random() < 0.5:
                    cv2.circle(p.art, (int(x + 24), int(y - s * 0.3)), int(s * 0.9), 190, 2, cv2.LINE_AA)
                y += s * 4.4
        return p

    def poster(self, o):
        """A few very large lines, a picture, and one small line at the foot."""
        p, r = self.paper(other=o), self.r
        y = r.uniform(130, 190)
        for i in range(r.randint(3, 5)):
            s = r.uniform(60, 135)
            p.say(p.w / 2, y, s, width=p.w * 0.9, face=p.head, align="c")
            y += s * 1.5
        q = r.uniform(250, 380)
        p.photo(p.w * 0.2, y - 40, p.w * 0.6, q)
        y += q + 40
        for i in range(r.randint(3, 6)):
            s = r.uniform(24, 44)
            p.say(p.w / 2, y, s, width=p.w * r.uniform(0.4, 0.9), align="c")
            y += s * 1.7
        p.say(p.w / 2, p.h - 40, 15, width=p.w * 0.6, align="c")
        return p

    def envelope(self, o):
        """Two addresses by hand, far apart, and a postmark over one of them."""
        p, r = self.paper(1600, 820, o), self.r
        for x, y, s, n in (
            (60, 80, r.uniform(22, 32), 4),
            (r.uniform(640, 800), r.uniform(400, 460), r.uniform(34, 50), r.randint(3, 5)),
        ):
            [
                p.say(
                    x + r.gauss(0, 8) + i * r.choice([0, 0, 12]),
                    y + i * s * 1.4,
                    s,
                    r.randint(1, 4),
                    760,
                    p.pen,
                    slope=r.gauss(-0.01, 0.01),
                )
                for i in range(n)
            ]
        p.photo(1420, 40, 130, 160)
        p.seal(1370, 150, 85)
        return p


class Kept:
    """One of pages.py's papers from its stored layers."""

    def __init__(self, f):
        z = np.load(f, allow_pickle=False)
        self.print, self.hand, self.art = (cv2.imdecode(z[k], 0) for k in ("print", "hand", "art"))
        self.h, self.w = self.art.shape
        T = json.loads(str(z["truth"]))
        self.kind = T["kind"]
        self.marks = T["marks"]
        self.lines = []
        for l in T["lines"]:
            x0, y0, x1, y1 = l["box"]
            X = np.linspace(x0, x1, K)
            self.lines.append(
                dict(
                    top=np.stack([X, np.full(K, y0)], 1),
                    bot=np.stack([X, np.full(K, y1)], 1),
                    by=l["by"],
                    row=l["row"],
                    n=l["n"],
                    cell=l["cell"],
                    other=False,
                )
            )


def papers(kinds, per, out, seed):
    """pages.py's papers as layers, 1600 pixels long."""
    from training.finder.pages import Gen, KINDS as ALL

    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    G = None
    for v in range(per):
        for k in kinds:
            f = f"{out}/{k}-{v}.npz"
            if os.path.exists(f):
                continue
            if time.time() - t0 > 40:
                print("more")
                return
            G = G or Gen(seed)
            G.seed(seed * 1000 + ALL.index(k) * 100 + v)
            try:
                p = getattr(G, k)(v)
                p.specimen()
            except AssertionError:
                G.seed(seed * 1000 + ALL.index(k) * 100 + v + 50000)
                p = getattr(G, k)(v)
                p.specimen()
            s = 1600 / max(p.h, p.w)
            z = lambda a: cv2.imencode(
                ".png", cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8)
            )[1]
            T = dict(
                kind=k,
                lines=[
                    dict(
                        box=[x * s for x in l["box"]],
                        by=l["by"],
                        row=l["row"],
                        n=len("".join(l["text"].split())),
                        cell=bool(l.get("cell")),
                    )
                    for l in p.lines
                    if any(c.isalnum() for c in l["text"])
                ],
                marks=[dict(kind=m["kind"], box=[x * s for x in m["box"]]) for m in p.marks],
            )
            np.savez(f, print=z(p.print * 255), hand=z(p.hand * 255), art=z(p.art), truth=json.dumps(T))
            print(f, len(T["lines"]), round(time.time() - t0, 1), flush=True)


def look(p):
    g = 255 - np.maximum(np.maximum(p.print, p.hand), p.art // 2)
    g = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for l in p.lines:
        cv2.polylines(
            g,
            [np.int32(np.concatenate([l["top"], l["bot"][::-1]]))],
            True,
            (0, 140, 0) if l["by"] == "print" else (220, 60, 0),
            1,
        )
    for m in p.marks:
        b = [int(x) for x in m["box"]]
        cv2.rectangle(g, b[:2], b[2:], (0, 0, 220), 1)
    return g


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "words" and a[1] == "join":
        join()
    elif a[0] == "words":
        words(int(a[1]))
    elif a[0] == "papers":
        papers(OLD_TRAIN, int(a[1]), D + "/papers", 61)
    elif a[0] == "show":
        m = Maker(a[2], 3)
        ims = []
        for k in a[3:] or KINDS + ["minutes"] + UNSEEN:
            t = time.time()
            p = m.make(k)
            g = look(p)
            print(k, g.shape, len(p.lines), "lines", round(time.time() - t, 3), "s")
            f = 800 / g.shape[0]
            ims.append(cv2.resize(g, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
        w = max(len(ims) // 2, 1)
        R = [np.concatenate(ims[i : i + w], 1) for i in range(0, len(ims), w)]
        W = max(x.shape[1] for x in R)
        cv2.imwrite(a[1], np.concatenate([np.pad(x, ((0, 0), (0, W - x.shape[1]), (0, 0))) for x in R]))
