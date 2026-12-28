"""The same text in two languages side by side, as certificates, letterheads and contracts here print it: Amharic on one side, English on the
other. The languages themselves show where the page is cut. Each side is then said by itself, from its top to its foot, and what stands across
both keeps its place between them. find() answers None for every other page, and then nothing here touches it.

Two short lists side by side are not enough: "ስም ... Name" in rows is a form or a list of words. Both sides must hold running text.
"""

import numpy as np

import layout
from reading import is_eth


def tongue(g):
    """1 Amharic, -1 Latin letters, 0 neither or too little to say."""
    e = sum(map(is_eth, g.text))
    a = layout.letters(g.text)
    return 0 if a < 3 else 1 if e >= 0.7 * a else -1 if e <= 0.1 * a else 0


def runs_on(g):
    return len(g.text.split()) >= 4 and layout.letters(g.text) >= 16


def side(g, x, h):
    return 0 if g.x0 < x - 0.4 * h and g.x1 > x + 0.4 * h else -1 if (g.x0 + g.x1) / 2 < x else 1


class Twins:
    def __init__(self, x, bands):
        self.x, self.bands = x, bands  # bands: [(left, right) or a list of what stands across or on one side only]


def cut_at(segs, h):
    """The place that best parts the two languages, and which one is on the left."""
    T = [(g, t) for g in segs if (t := tongue(g))]
    best = (0, None, 0)
    if sum(t > 0 for _, t in T) < 3 or sum(t < 0 for _, t in T) < 3:
        return None, 0
    for x in {round(v) for g, t in T for v in (g.x0 - 0.3 * h, g.x1 + 0.3 * h)}:
        for left in (1, -1):
            s = [(side(g, x, h), t) for g, t in T]
            good = [sum(a == k and t == left * -k for a, t in s) for k in (-1, 1)]
            bad = sum(a and t != left * -a for a, t in s)
            n = min(good) - 2 * bad
            if n > best[0] and bad <= 0.1 * sum(good):
                best = n, x, left
    return best[1:]


def middle(segs, x, h):
    """The same cut in the middle of the bare strip it stands in."""
    v = [g for g in segs if side(g, x, h)]
    a = max([g.x1 for g in v if side(g, x, h) < 0 and g.x1 < x + 0.5 * h], default=x)
    b = min([g.x0 for g in v if side(g, x, h) > 0 and g.x0 > x - 0.5 * h], default=x)
    return (a + b) / 2


def find(segs, r, h):
    segs = [g for g in segs]
    x, left = cut_at(segs, h)
    if x is None:
        return None
    x = middle(segs, x, h)
    if any((t := r.around(q))[0] + h < x < t[2] - h for q in r.tables):
        return None  # the columns of a ruled table
    bands, now = [], []

    def close():
        nonlocal now
        L, R = ([g for g in now if side(g, x, h) == k] for k in (-1, 1))
        lt, rt = ([g for g in S if tongue(g)] for S in (L, R))
        two = False
        if len(lt) > 1 and len(rt) > 1:
            a, b = ((min(g.y0 for g in S), max(g.y1 for g in S)) for S in (lt, rt))
            two = min(a[1], b[1]) - max(a[0], b[0]) > 0.5 * min(a[1] - a[0], b[1] - b[0])
            two = two and all(
                sum(layout.letters(g.text) for g in S if tongue(g) == k) >= 0.8 * sum(layout.letters(g.text) for g in S)
                for S, k in ((lt, left), (rt, -left))
            )
        if two:  # a date over one side only stands before both
            t = max(a[0], b[0]) - 0.5 * h
            early = [g for g in now if g.y1 < t]
            if early:
                bands.append(early)
                L, R = ([g for g in S if g.y1 >= t] for S in (L, R))
        if now:
            bands.append((L, R) if two else now)
        now = []

    for g in sorted(segs, key=lambda g: g.cy):
        if side(g, x, h) == 0 and g.text:
            close()
            bands.append([g])
        else:
            now.append(g)
    close()
    body = [b for b in bands if isinstance(b, tuple) and all(sum(map(runs_on, S)) > 1 for S in b)]
    if not body:
        return None
    return Twins(x, bands)


def across(segs, x, h):
    """Lines the finder drew over the cut although each side holds its own language: they are to be cut there."""
    out = []
    for g in segs:
        if side(g, x, h) or not g.toks or g.rtl:
            continue
        k = [
            sum(is_eth(c) - (c.isascii() and c.isalpha()) for t, v in g.toks if (v > x) == q for c in t)
            for q in (False, True)
        ]
        if k[0] * k[1] < 0 and min(map(abs, k)) > 1:
            out.append(g)
    return out


def paragraphs(segs, h):
    """One side as it was set: row after row, with a new paragraph after a wide space or a line that ends early."""
    good = [g for g in segs if runs_on(g)]
    a, z = (min(g.x0 for g in good), max(g.x1 for g in good)) if good else (-1e9, 1e9)
    scrap = [
        g
        for g in segs
        if g.conf < 0.8 and sum(c.isalnum() for c in g.text) < 4 and (g.x1 < a + 0.5 * h or g.x0 > z - 0.5 * h)
    ]  # a doubtful mark beside the column is no word of its sentence
    R = layout.rows([g for g in segs if not any(g is q for q in scrap)])
    L = []
    for row in R:
        cur = [row[0]]
        for g in row[1:]:
            cur.append(g)
        L.append((cur, min(g.x0 for g in cur), max(g.x1 for g in cur), float(np.mean([g.cy for g in cur]))))
    if not L:
        return []
    x0, x1 = min(l[1] for l in L), max(l[2] for l in L)
    W = x1 - x0
    step = float(np.median(np.diff([l[3] for l in L]))) if len(L) > 1 else 2 * h
    out = []
    full = lambda l: l[2] > x1 - 0.12 * W
    for i, l in enumerate(L):
        p = L[i - 1] if i else None
        mid = abs((l[1] + l[2]) / 2 - (x0 + x1) / 2) < 0.08 * W and l[2] - l[1] < 0.8 * W
        words = " ".join(g.text for g in l[0])
        fresh = p is None or not full(p) or l[3] - p[3] > 1.6 * step or mid and not full(l) and l[1] > x0 + 0.1 * W
        head = i == 0 and mid and len(words) < 60 and layout.letters(words) > 3
        if fresh:
            out.append(dict(type="heading" if head else "item" if layout.START.match(words) else "text", runs=[]))
        out[-1]["runs"] += [layout.run(g) for g in l[0]]
    out += [dict(type="text", runs=[layout.run(g)]) for g in scrap]
    for b in out:
        a = np.float64([q["box"] for q in b["runs"]])
        b["box"] = [float(v) for v in (*a[:, :2].min(0), *a[:, 2:].max(0))]
    return out


def compose(two, put, h):
    """Every band in turn; put() is the layout as it is for any other page."""
    out = []
    for b in two.bands:
        if isinstance(b, tuple):
            body = all(sum(map(runs_on, S)) > 1 for S in b)
            for S in b:
                out += paragraphs(S, h) if body else put(S)
        else:
            out += put(b)
    return out
