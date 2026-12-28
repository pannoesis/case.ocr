"""What the reader gave, put in order before it is kept. Everything after this (the page on the screen, corrections, all downloads) sees one and
the same page, so a price stands beside its own name in all of them or in none.

  level    A photo of a slip is seldom flat: its lines may lean more at the foot than at the head. The reader turns the whole page by one angle;
           what leans after that is measured in the ink and taken out, of the picture and of every place on it together.
  once     A piece the reader gave twice at one place is kept once.
  rules    A printed or dotted line that nobody could read is not writing. It stays on the picture.
  rows     Pieces of one block that stand on different rows are parted, and an amount goes to the row it stands on.
  second   A small line printed under a question is its second language.
"""

import cv2
import numpy as np

import say
from say import LOOSE, amount


def mid(b):
    return (b[1] + b[3]) / 2


def shared(a, b):
    return min(a[3], b[3]) - max(a[1], b[1])  # height two pieces have in common; under nought they stand apart


def around(B):
    return [min(b[0] for b in B), min(b[1] for b in B), max(b[2] for b in B), max(b[3] for b in B)]


def places(b):
    """Every place inside a block, each once."""
    return [b.get("box")] + [r["box"] for r in say.runs(b)] + [o.get("box") for o in b.get("options", [])]


# ---- level
def lean(g, R):
    """(at the middle of the page, how much more at its foot): how far lines sink for each dot to the right, or None when they are level.
    Each piece of writing is sheared by many slopes; at the right one its rows of ink are sharpest. All pieces vote, wide ones most."""
    H, W = g.shape
    S = np.linspace(-0.1, 0.1, 81)
    V, Y = [], []
    tall = [r["box"][3] - r["box"][1] for r in R]
    if len(R) < 4:
        return None
    h0 = float(np.median(tall))
    for r in R:
        x0, y0, x1, y1 = (int(round(v)) for v in r["box"])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if x1 - x0 < 3 * (y1 - y0) or y1 - y0 < 6:
            continue
        v = g[y0:y1, x0:x1]
        lim, _ = cv2.threshold(cv2.GaussianBlur(v, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = np.clip(lim - v.astype(np.float32), 0, None)
        y, x = np.nonzero(ink > 4)
        if len(x) < 40:
            continue
        k = ink[y, x]
        c = (x1 - x0) / 2
        pad = int(0.1 * (x1 - x0)) + 2
        s = np.empty(len(S))
        for i, a in enumerate(S):
            q = y - a * (x - c) + pad
            f = np.floor(q).astype(int)
            t = q - f
            p = (
                np.bincount(f, k * (1 - t), y1 - y0 + 2 * pad + 2)
                + np.bincount(f + 1, k * t, y1 - y0 + 2 * pad + 2)[: y1 - y0 + 2 * pad + 2]
            )
            s[i] = np.square(np.diff(p)).sum()
        V.append(s / s.max() * (x1 - x0))
        Y.append((y0 + y1) / 2 / H - 0.5)
    if len(V) < 4:
        return None
    V, Y = np.array(V), np.array(Y)
    best = (-1.0, 0.0, 0.0)
    flat = V[:, 40].sum()
    for a in np.linspace(-0.07, 0.07, 57):
        for b in np.linspace(-0.12, 0.12, 49):
            s = a + b * Y
            if np.abs(s).max() > 0.098:
                continue
            v = (
                float(V[np.arange(len(V)), np.round((s + 0.1) / 0.0025).astype(int)].sum())
                - 0.02 * V.max(1).sum() * abs(b) / 0.12
            )
            if v > best[0]:
                best = (v, a, b)
    v, a, b = best
    far = max(abs(a - b / 2), abs(a + b / 2)) * (max(r["box"][2] for r in R) - min(r["box"][0] for r in R))
    return (a, b) if far > 0.35 * h0 and v > 1.05 * flat else None


def level(page, im):
    """The picture with its lines made level, and every place on it moved along."""
    R = [r for b in page["blocks"] for r in say.runs(b)]
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    s = lean(g, R)
    if s is None:
        return im
    a, b = s
    c = W / 2
    at = lambda y: a + b * (y / H - 0.5)
    # a dot (x, y) of the old picture comes to y - at(y) * (x - c); for the new picture that is turned round
    x = np.arange(W, dtype=np.float32)[None].repeat(H, 0)
    y = np.arange(H, dtype=np.float32)[:, None]
    d = x - c
    old = (y + (a - b / 2) * d) / (1 - b * d / H)
    im = cv2.remap(im, x, old.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    seen = set()
    for q in page["blocks"]:
        for p in places(q):
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            m, k = mid(p), at(mid(p))
            h = p[3] - p[1]
            n = m - k * ((p[0] + p[2]) / 2 - c)
            h = max(0.6 * h, h - abs(k) * (p[2] - p[0]))
            p[1], p[3] = (round(float(min(H, max(0, v))), 1) for v in (n - h / 2, n + h / 2))
        if q["type"] not in ("table", "picture") and (L := [p for p in places(q)[1:] if p]):
            q["box"] = around(L)
    page["straightened"] = [round(float(v), 4) for v in s]
    return im


# ---- once, rules
def drop(page, gone):
    """Takes pieces out, and what is empty after that. A cell or a question may be empty; a block of writing may not."""
    if not gone:
        return
    keep = lambda R: [r for r in R if id(r) not in gone]
    out = []
    for b in page["blocks"]:
        had = b["type"] == "field" and b["answer"]
        if b["type"] == "field":
            for k in ("number", "label", "second", "answer"):
                b[k] = keep(b[k])
            for o in b["options"]:
                o["runs"] = keep(o["runs"])
        elif b["type"] == "table":
            for c in b["cells"]:
                at = {n for n, r in enumerate(c["runs"]) if n in c.get("breaks", [])}
                R, B = [], []
                for n, r in enumerate(c["runs"]):
                    if n in at and R:
                        B.append(len(R))
                    if id(r) not in gone:
                        R.append(r)
                c["runs"], c["breaks"] = R, [n for n in dict.fromkeys(B) if n < len(R)]
        elif "runs" in b and b["type"] != "picture":
            b["runs"] = keep(b["runs"])
        if b["type"] in LOOSE and not b["runs"] or b["type"] == "field" and not say.runs(b) and not b["options"]:
            continue
        if b["type"] in LOOSE:
            b["box"] = around([r["box"] for r in b["runs"]])
        if b["type"] == "field" and had and not b["answer"] and not b["options"]:
            b["unclear"] = True  # only its line to write on was there: no answer was seen
        out.append(b)
    page["blocks"] = out


def cover(a, b):
    """How much of the smaller of two places lies in the other."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), shared(a, b)
    s = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / s if w > 0 and h > 0 and s > 0 else 0.0


def once(page):
    L = [(b, r) for b in page["blocks"] for r in say.runs(b)]
    gone = set()
    held = lambda b, r: b["type"] == "field" and b["sign"] and any(r is x for x in b["answer"])
    for i, (b, r) in enumerate(L):
        for c, q in L[i + 1 :]:
            if id(r) in gone:
                break
            if id(q) in gone:
                continue
            if r["unread"] and q["unread"]:  # the same writing as loose ink and as a signature: the signature stays
                if cover(r["box"], q["box"]) > 0.7:
                    gone.add(id(r) if held(c, q) and not held(b, r) else id(q))
            elif (
                r["text"] == q["text"]
                and r["text"]
                and cover(r["box"], q["box"]) > 0.9
                and abs((r["box"][2] - r["box"][0]) - (q["box"][2] - q["box"][0])) < 3
            ):
                gone.add(id(q))
    drop(page, gone)


def ruled(g, box):
    """Only a line, whole or of dots or dashes: its ink lies in one low row that goes on from side to side, and the paper is bare above and below."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0 = max(0, x0), max(0, y0)
    v = g[y0:y1, x0:x1]
    h, w = v.shape
    if h < 6 or w < 1.1 * h:
        return False
    v = cv2.GaussianBlur(v, (3, 3), 0).astype(np.float32)
    dark = np.median(v) - v
    k = max(2, int(0.16 * h))
    row = np.convolve(dark.mean(1), np.ones(k) / k, "valid")
    at = int(row.argmax())
    m = 1 + (h > 13)
    line = dark[at : at + k].max(0)
    rest = np.delete(dark, np.s_[max(0, at - m) : at + k + m], 0)
    if rest.shape[0] < 3:
        return False
    # the edge of a frame or of the next row may touch the first or the last dot of the piece
    rest = rest[1:-1] if rest.shape[0] > 6 else rest
    ink = np.percentile(line, 80)
    run = line > 0.4 * ink
    edge = np.flatnonzero(np.diff(np.r_[1, run.astype(int), 1]))
    holes = [(z - a) / (1.5 if a == 0 or z == len(line) else 0.6) for a, z in zip(edge[::2], edge[1::2])]
    tall = (rest > 0.5 * ink).sum(0) >= max(2, 0.15 * h)
    at = np.flatnonzero(np.diff(np.r_[0, tall.astype(int), 0]))
    wide = max((z - a for a, z in zip(at[::2], at[1::2])), default=0)  # one figure alone on a long line is writing
    return bool(ink > 5 and tall.mean() < 0.1 and wide < 0.2 * h and run.mean() > 0.35 and max(holes, default=0) < h)


def rules(page, im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    drop(
        page,
        {
            id(r)
            for b in page["blocks"]
            if not (b["type"] == "field" and b["sign"])
            for r in say.runs(b)
            if r["unread"] and ruled(g, r["box"])
        },
    )


# ---- rows
def level_with(a, b):
    return shared(a, b) > 0.4 * min(a[3] - a[1], b[3] - b[1])


def rowed(R):
    """Pieces by the rows they stand on, from the head down, each row from the left."""
    rows = []
    for r in sorted(R, key=lambda r: mid(r["box"])):
        q = next((q for q in rows if all(level_with(r["box"], x["box"]) for x in q)), None)
        q.append(r) if q else rows.append([r])
    for q in rows:
        q.sort(key=lambda r: r["box"][0])
    return rows


def running(rows, h):
    """Lines of one paragraph: each below the other, none with a hole in it."""
    B = [around([r["box"] for r in q]) for q in rows]
    hole = any(y["box"][0] - x["box"][2] > 2.5 * h for q in rows for x, y in zip(q, q[1:]))
    return (
        not hole
        and all(min(a[2], b[2]) - max(a[0], b[0]) > 0.5 * min(a[2] - a[0], b[2] - b[0]) for a, b in zip(B, B[1:]))
        and not any(amount(r) for q in rows for r in q)
    )


def rows(page):
    out, h = [], float(np.median([r["box"][3] - r["box"][1] for b in page["blocks"] for r in say.runs(b)] or [1]))
    block = lambda b, R: {**b, "runs": R, "box": around([r["box"] for r in R])}
    for b in page["blocks"]:
        if (
            b["type"] == "field"
            and len(b["answer"]) == 1
            and amount(b["answer"][0])
            and b["label"]
            and not b["options"]
            and not b["second"]
        ):
            a, L = b["answer"][0], around([r["box"] for r in b["number"] + b["label"]])
            if a["box"][0] > L[2] and shared(a["box"], L) <= 0:
                out += [block(dict(type="text"), b["number"] + b["label"]), block(dict(type="text"), [a])]
                continue
        if b["type"] not in LOOSE or len(b["runs"]) < 2:
            out.append(b)
            continue
        q = rowed(b["runs"])
        out += [b] if len(q) == 1 or running(q, h) else [block(b, x) for x in q]
    loose = lambda b: b["type"] in LOOSE
    # an amount that has no name beside it in its own block goes to the row it stands on, whichever block that is
    for b in [b for b in out if loose(b)]:
        if len(b["runs"]) != 1 or not amount(b["runs"][0]):
            continue
        a = b["runs"][0]["box"]
        best = None
        for c in out:
            if c is b or not loose(c) or not c["runs"]:
                continue
            last = max(c["runs"], key=lambda r: r["box"][2])
            if (
                any(amount(r) and r["box"][0] - c["box"][0] > 3 * h for r in c["runs"])
                or last["box"][2] > a[0] + 2
                or not level_with(last["box"], a)
                or len(rowed(c["runs"])) > 1
            ):
                continue
            if best is None or last["box"][2] > best[0]:
                best = (last["box"][2], c)
        if best and not any(
            best[0] - 2 < r["box"][0] < a[0] - 2 and level_with(r["box"], a)
            for c in out
            if c is not b
            for r in say.runs(c)
        ):
            c = best[1]
            c["runs"] = c["runs"] + b["runs"]
            c["box"] = around([r["box"] for r in c["runs"]])
            b["runs"] = []
            c["type"] = "text" if c["type"] == "item" else c["type"]
    page["blocks"] = [b for b in out if not loose(b) or b["runs"]]


# ---- second
def second(page):
    """A small line right under a question goes to it. One line of small print may serve two questions, so each piece goes by itself."""
    size = lambda r: (
        (r["box"][3] - r["box"][1]) / (1.12 if say.ethiopic(r["text"]) else 1.42)
    )  # a box round Fidel is close to its letters, one round Latin leaves room for tails
    Q = [b for b in page["blocks"] if b["type"] == "field" and b["label"] and not b["second"]]
    for b in page["blocks"]:
        if b["type"] != "text":
            continue
        for r in list(b["runs"]):
            x0, y0, x1, y1 = r["box"]
            best = None
            if r["unread"] or any(c.isdigit() for c in r["text"]) or say.ethiopic(r["text"]):
                continue
            for q in Q:
                a, t, c, e = L = around([l["box"] for l in q["label"]])
                h = e - t
                gap = y0 - e
                over = min(c, x1) - max(a, x0)
                if (
                    q["second"]
                    or not any(say.ethiopic(l["text"]) for l in q["label"])
                    or over <= 0.5 * (x1 - x0)
                    or not -0.4 * h < gap < 0.8 * h
                    or abs(x0 - a) > 3 * h
                    or size(r) > 1.02 * max(map(size, q["label"]))
                ):
                    continue
                if best is None or gap < best[0]:
                    best = (gap, q)
            if best:
                best[1]["second"] = [r]
                best[1]["box"] = around([best[1]["box"], r["box"]])
                b["runs"].remove(r)
        if b["runs"]:
            b["box"] = around([r["box"] for r in b["runs"]])
    page["blocks"] = [b for b in page["blocks"] if b["type"] not in LOOSE or b["runs"]]


def settle(page, im):
    """The page and its picture as they are kept. A page that came as typed text has true places already."""
    if not page["blocks"]:
        return im
    if not page.get("own_text"):
        im = level(page, im)
        once(page)
        rules(page, im)
        rows(page)
    second(page)
    say.count(page)
    return im
