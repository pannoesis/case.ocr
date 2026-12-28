"""Two things looked at twice: figures, and what the frame of a certificate leaves behind."""

import re

import cv2
import numpy as np

from reading import OrtOCR, is_eth

DOUBT = 0.6
LOG = None  # a list, for measuring
digits = lambda t: "".join(c for c in t if c.isdigit())
DATE = re.compile(r"([0-3]?\d/)?[0-3]?\d/(19|20)\d\d$")  # 02/11/2011, 27/2011: a law number such as 1243/2013 is none
TALL = "0123456789/()"  # signs as tall as a figure


def strokes(g, b, h):
    """How many separate tall signs stand in this box: 10 for 02/11/2011. None where they touch each other, are broken or too faint to tell."""
    x0, y0, x1, y1 = int(max(0, b[0])), int(max(0, b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    p = g[y0:y1, x0:x1]
    if p.shape[0] < 6 or p.shape[1] < 6:
        return None
    k = 48 / p.shape[0]
    p = cv2.resize(p, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    lim, m = cv2.threshold(p, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if p[m == 0].mean() - p[m > 0].mean() < 50 if m.any() and not m.all() else True:
        return None
    n, _, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    st = st[1:n]
    st = st[st[:, 4] > 12]
    if not len(st):
        return None
    t = np.percentile(st[:, 3], 75)
    tall = st[st[:, 3] > 0.7 * t]
    mid = st[(st[:, 3] > 0.35 * t) & (st[:, 3] <= 0.7 * t)]
    if len(mid) or t < 18 or (tall[:, 3] > 1.45 * t).any() or (tall[:, 2] > 1.05 * t).any():
        return None  # broken, or two that touch
    return len(tall)


def within(a, b):
    i = iter(b)
    return all(c in i for c in a)


def whole(w, b, far, h):
    """A number from the first to the last of its ink: signs the reader passed over stand as close as those it read. (left, right), within far."""
    x0, x1 = b[0], b[2]
    a, z = int(max(0, far[0])), int(min(w.shape[1], far[1]))
    y0, y1 = int(max(0, b[1] + 0.15 * (b[3] - b[1]))), int(b[3] - 0.15 * (b[3] - b[1]))
    c = np.flatnonzero((w[y0:y1, a:z] < 150).any(0)) + a
    for x in c[c > x1]:
        if x - x1 > 0.3 * h:
            break
        x1 = float(x)
    for x in c[c < x0][::-1]:
        if x0 - x > 0.3 * h:
            break
        x0 = float(x)
    return max(a, x0 - 1), min(z, x1 + 2)


def figures(ocr, s, segs, h):
    """A number read by the Amharic reader is shown to Indra's own as well, and its signs are counted on the paper. Where the readers disagree, or
    the count says that a sign is missing, the number is marked doubtful: nothing in a wrong date shows that it is wrong. It is then read again at
    other widths; a reading that has as many signs as the paper, and no rival, takes its place. The mark stays."""
    jobs = []
    for g in segs:
        if g.fixed or not g.text or not any(map(is_eth, g.text)) or not g.toks:
            continue
        q = [(c, x) for t, x in g.toks for c in t if not c.isspace()]
        w = g.text.split()
        o = 0
        if len(q) != sum(map(len, w)):
            continue
        for i, v in enumerate(w):
            if len(digits(v)) > 1 and not any(map(is_eth, v)):
                a, b = q[o][1], q[o + len(v) - 1][1]
                before = q[o - 1][1] if o else None
                after = q[o + len(v)][1] if o + len(v) < len(q) else None
                m = 0.5 * (b - a) / max(1, len(v) - 1) + 0.25 * g.h
                jobs.append(
                    (
                        g,
                        o,
                        v,
                        [
                            max(g.x0 - 2, a - m, -1 if before is None else before + 0.35 * (a - before)),
                            g.y0,
                            min(g.x1 + 2, b + m, 1e9 if after is None else after - 0.35 * (after - b)),
                            g.y1,
                            1.0,
                        ],
                        i,
                        (
                            g.x0 - 2 if before is None else before + 0.3 * (a - before),
                            g.x1 + 2 if after is None else after - 0.3 * (after - b),
                        ),
                    )
                )
            o += len(v)
    if not jobs:
        return
    for j in jobs:
        j[3][0], j[3][2] = whole(s.w, j[3], j[5], h)
    ask = lambda p, r=ocr: OrtOCR.recognize(r, p, np.float32([j[3] for j in jobs]))
    one = ask(s.g)
    two = ask(s.w) if s.w is not s.g else one
    swap = []
    for (g, o, v, b, i, _), p, q in zip(jobs, one, two):
        n = strokes(s.g, b, h)
        have = sum(c in TALL for c in v)
        short = n is not None and 0 < n - have < 4
        sure = min(g.sure[o : o + len(v)]) if len(g.sure) >= o + len(v) else g.conf
        apart = digits(v) not in (digits(p[0]), digits(q[0]))
        new = None
        if short:
            new = again(ocr, s, b, n, v, [p[0], q[0]])
        if new and not DATE.match(new.strip(".,:;")):
            new = None  # one stray stroke must not lengthen a right number: only dates are mended
        if short and min(p[1], q[1]) > 0.97 and digits(p[0]) == digits(q[0]) == digits(v):
            short = False  # both others are sure of the same figures
        t = p[0].strip(" .,:;-'\"")
        lost = len(digits(t)) - len(digits(v))
        if (
            not new
            and "/" in v
            and n in (None, sum(c in TALL for c in t))
            and p[0] == q[0]
            and p[1] > 0.8
            and 0 < lost < 4
            and all(c.isdigit() or c in "/().-,:" for c in t)
            and t.count("/") == v.count("/")
            and not DATE.match(v.strip(".,:;"))
            and DATE.match(t)
            and within(digits(v), digits(t))
        ):
            new = t + (v[-1] if v[-1] in ".,:" else "")  # a date of ours with figures missing
        if LOG is not None:
            LOG.append(dict(ours=v, sure=sure, g=p[0], gc=float(p[1]), w=q[0], wc=float(q[1]), n=n, have=have, new=new))
        if apart or short:
            g.sure = list(g.sure)
            for j in range(o, min(o + len(v), len(g.sure))):
                g.sure[j] = min(g.sure[j], DOUBT)
        if new:
            swap.append((g, o, i, v, new))
    for g, o, i, v, new in reversed(swap):  # from the back, so that the places before stay
        w = g.text.split()
        w[i] = new
        g.text = " ".join(w)
        g.sure = [*g.sure[:o], *[DOUBT] * len(new), *g.sure[o + len(v) :]]
        g.toks = []


def again(ocr, s, b, n, v, said):
    """Other readings of this number, stretched to other widths, by both readers. The one that fits the count, if it is the only one or clearly ahead."""
    x0, y0, x1, y1 = int(max(0, b[0])), int(max(0, b[1])), int(np.ceil(b[2])), int(np.ceil(b[3]))
    c = cv2.copyMakeBorder(s.g[y0:y1, x0:x1], 4, 4, 4, 4, cv2.BORDER_REPLICATE)
    votes = {}
    for f in (1.0, 1.25, 1.5, 1.8, 2.2):
        p = cv2.resize(c, None, fx=2 * f, fy=2, interpolation=cv2.INTER_CUBIC)
        q = np.float32([[0, 0, p.shape[1], p.shape[0], 1.0]])
        said = said + [OrtOCR.recognize(ocr, p, q)[0][0], OrtOCR.recognize(ocr.reader, p, q, vertical=True)[0][0]]
    for t in said:
        t = t.strip(" .,:;-'\"")
        if (
            t
            and all(c.isdigit() or c in "/().-,:" for c in t)
            and sum(c in TALL for c in t) == n
            and sum(c == "/" for c in t) == v.count("/")
        ):
            votes[t] = votes.get(t, 0) + 1
    r = sorted(votes.items(), key=lambda q: -q[1])
    return r[0][0] + (v[-1] if v[-1] in ".,:" else "") if r and (len(r) == 1 or r[0][1] > 2 * r[1][1]) else None


def frame(segs, s, r, h):
    """The drawn border of a certificate: a piece nobody could read, close to the edge of the paper and in no table, through whose middle a line
    runs from outside. Writing stands on a line, never in the middle of one. Anything read, be it one figure, stays: a scrap shown does less
    harm than a word hidden."""
    ink = s.w < 128
    H, W = ink.shape
    out = []
    L = lambda v, n: int(min(max(0, v), n))
    T = [r.around(t) for t in r.tables]

    def runs(x0, x1, y0, y1, way):
        p = ink[L(y0, H) : L(y1, H), L(x0, W) : L(x1, W)]
        return p.shape[way] > 1.2 * h and p.any(1 - way).mean() > 0.9

    for g in segs:
        x, w = (g.x0 + g.x1) / 2, g.x1 - g.x0
        if g.text or any(t[0] - h < x < t[2] + h and t[1] - h < g.cy < t[3] + h for t in T):
            out.append(g)
            continue
        y0, y1, x0, x1 = g.y0 + 0.3 * g.h, g.y1 - 0.3 * g.h, g.x0 + 0.3 * w, g.x1 - 0.3 * w
        flat = min(g.cy, H - g.cy) < 0.12 * H and all(
            (runs(g.x0 - 6 * h, g.x0 - 0.5 * h, y0, y1, 1), runs(g.x1 + 0.5 * h, g.x1 + 6 * h, y0, y1, 1))
        )
        tall = (
            min(x, W - x) < 0.08 * W
            and w < 3 * h
            and runs(x0, x1, g.y0 - 2.5 * h, g.y0 - 0.3 * h, 0)
            and runs(x0, x1, g.y1 + 0.3 * h, g.y1 + 2.5 * h, 0)
        )
        if not flat and not tall:
            out.append(g)
    return out
