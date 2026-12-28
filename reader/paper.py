"""One page through everything: page(ocr, grey picture) -> what the paper says, as blocks in reading order."""

import os
import time

import cv2
import numpy as np

from reading import EthiopicOCR, OrtOCR, Seg, is_eth
import layout
import picture
import second
import twins
from ruled import INK, Rules

UNSURE = 0.80  # a word whose weakest letter is under this is marked
UNREAD = 0.55  # a line under this is not shown as read


def inked(ink, q, h):
    """Boxes of writing inside a table cell where the line finder saw none: a lone digit, a dash, a tick."""
    x0, y0, x1, y1 = (int(v) for v in q)
    m = max(2, int(0.12 * h))
    p = ink[y0 + m : y1 - m, x0 + m : x1 - m]
    if p.size == 0 or p.sum() < 0.06 * h * h:
        return None
    ys, xs = np.flatnonzero(p.any(1)), np.flatnonzero(p.any(0))
    a, b = xs[0], xs[-1] + 1
    c, d = ys[0], ys[-1] + 1
    return (
        None
        if d - c < 0.3 * h or b - a < 3 or d - c > 2.2 * h
        else [x0 + m + a, y0 + m + c, x0 + m + b, y0 + m + d, 1.0]
    )


def more(ocr, s, segs, r, h):
    """A question with nothing found after it: look at the paper there. Ink means it was answered, read or not; only bare paper is blank."""
    R = layout.label_marks(segs, r, h)
    add = []
    for row in R:
        for i, g in enumerate(row):
            if g.role != "label" or i + 1 < len(row) and row[i + 1].role != "label":
                continue
            end = (
                row[i + 1].x0 - 0.2 * h
                if i + 1 < len(row)
                else min(
                    [x1 for x0, x1, y in r.write if abs(x0 - g.x1) < 2 * h and abs(y - g.y1) < h] or [g.x1 + 9 * h]
                )
            )
            x0, y0, x1, y1 = (
                int(g.x1 + 0.25 * h),
                int(max(0, g.y0 - 0.35 * h)),
                int(min(end, s.g.shape[1])),
                int(g.y1 + 0.2 * h),
            )
            if x1 - x0 < h or any(
                t[0] < x1 and t[2] > x0 and t[1] < g.cy < t[3] for t in [r.around(t) for t in r.tables]
            ):
                continue
            p = r.ink[y0:y1, x0:x1]
            c = np.flatnonzero(p.sum(0) > 1)
            q = np.flatnonzero(p.sum(1) > 1)
            if len(c) > 0.25 * h and len(q) > 0.3 * h:
                add.append([x0 + c[0], y0 + q[0], x0 + c[-1] + 1, y0 + q[-1] + 1, 1.0])
    for g in segs:
        g.role = ""
    return segs + ocr.read(s, np.float32(add)) if add else segs


def apart(ocr, s, segs, r, h):
    """Two questions with no room between them: the answer to the first is stuck to the front of the second. Cut it off where the asking words begin."""
    R = layout.label_marks(segs, r, h)
    jobs, new = [], []
    for row in R:
        for g, n in zip(row, row[1:]):
            if (
                g.role != "label"
                or n.role != "label"
                or n.x0 - g.x1 > 2.5 * h
                or getattr(n, "bi", 0)
                or n.fixed
                or not n.toks
                or layout.START.match(n.text)
            ):
                continue
            w = layout.words(n)
            c = []
            for i in range(max(1, len(w) - 3), len(w)):
                t = " ".join(v[0] for v in w[i:])
                if layout.asks(t):
                    x, z = layout.gap(r.ink, n.box, (w[i - 1][2] + w[i][1]) / 2, 0.6 * h)
                    c.append((w[i][0] in layout.FIRST, z, -i, x))
            if not c:
                continue
            x = max(c)[3]
            p = [b for b in (layout.trim(r.ink, [n.x0, n.y0, x, n.y1]), layout.trim(r.ink, [x, n.y0, n.x1, n.y1])) if b]
            if len(p) == 2 and min(b[2] - b[0] for b in p) > 0.3 * h:
                jobs.append((n, len(new)))
                new += p
    if jobs:
        got = ocr.read(s, [[*b, 1.0] for b in new])
        for n, a in jobs:
            q = got[a + 1]
            if q.text and (layout.asks(q.text) or layout.END.search(q.text)):  # still a question without them
                for x in got[a : a + 2]:
                    x.src = n.src
                segs = [g for g in segs if g is not n] + got[a : a + 2]
    for g in segs:
        g.role = ""
    return segs


def bare(blocks, s, h):
    """Blank is said only of paper seen to be bare: from the question to the next one, and as high as a hand writes above its line.
    Broken, faint or misplaced ink there, or a piece that went elsewhere, makes it unclear instead."""
    sure = lambda x: (
        layout.asks(x["text"]) or layout.END.search(x["text"]) and x["conf"] >= 0.9 or layout.bilingual(x["text"])
    )  # a "question" by its place alone may be the answer
    H, W = s.g.shape
    asked = [
        x["box"]
        for b in blocks
        if b["type"] == "field"
        for x in b["number"] + [x for x in b["label"] if b["blank"] or sure(x)] + b["second"]
    ]
    rest = [x["box"] for b in blocks for x in runs(b) if x["box"] not in asked]
    p = s.g.astype(np.float32)
    d = cv2.GaussianBlur(p, (0, 0), 1.5 * h) - cv2.GaussianBlur(p, (0, 0), 0.08 * h)
    ink = (s.fine < INK).astype(np.uint8)
    seen = np.ones_like(ink)
    for a in rest:
        seen[max(0, int(a[1]) - 2) : int(a[3]) + 2, max(0, int(a[0]) - 2) : int(a[2]) + 2] = (
            0  # what was read is accounted for
        )
    for a in asked:
        seen[max(0, int(a[1])) : int(a[3]) + 2, max(0, int(a[0]) - 2) : int(a[2] + 0.4 * h)] = 0
    for b in blocks:
        if b["type"] != "field" or not b["blank"] or not b["label"]:
            continue
        a = b["label"][-1]["box"]
        c = (a[1] + a[3]) / 2
        x0 = a[2] + 0.4 * h
        x1 = min([a[2] + 14 * h, W, *[q[0] for q in asked if q[0] > a[2] and q[1] < c < q[3]]])
        y0, y1 = max(0, a[1] - 0.9 * h), min(H, a[3] - 0.1 * h)
        if x1 - x0 < h:
            continue
        near = any(
            min(q[2], x1) - max(q[0], x0) > 0.4 * h and min(q[3], a[3]) - max(q[1], y0) > 0.5 * (q[3] - q[1])
            for q in rest
        )
        Z = np.s_[int(y0) : int(y1), int(x0) : int(x1)]
        q, k = d[Z], seen[Z]
        m = float(np.median(q))
        faint = q > m + max(
            5.5, 4.5 * 1.48 * float(np.median(np.abs(q - m)))
        )  # faint pencil counts: darker than the paper just there
        q = ((ink[Z] > 0) | faint).astype(np.uint8) * k
        n, _, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(q, np.ones((3, 3), np.uint8)), connectivity=8)
        up = [
            z for z in st[1:] if z[3] > 0.35 * h and z[2] < 12 * h
        ]  # strokes that stand up; dots, dashes and lines do not
        if near or sum(z[2] for z in up) > 0.4 * h:
            b["blank"], b["unclear"] = False, True


def wipe(g, ticks, h, paper=None):
    """The picture without its tick boxes, in the colour of the paper beside each."""
    g = g.copy()
    m = max(3, int(0.13 * h))
    for (x0, y0, x1, y1), _ in ticks:
        a, b, c, d = max(0, int(y0) - m), int(y1) + m + 1, max(0, int(x0) - m), int(x1) + m + 1
        g[a:b, c:d] = np.percentile(g[max(0, a - m) : b + m, max(0, c - m) : d + m], 85) if paper is None else paper
    return g


def ours(ocr, gray, turn=True):
    """Our way: (sheet, blocks) or None when the page is not Ethiopic and is Indra's own to read."""
    ocr.fresh()
    ocr.wide = False
    said = published(ocr, gray, turn)
    kept = ocr.said, ocr.given
    s = ocr.sheet(gray, turn)
    if s.vertical:
        return None
    boxes = ocr.find(s)
    mine = (
        None if ocr.finder is None or (s.up is None and os.environ.get("OCR_FLAT") == "indra") else ocr.own(s, boxes)
    )  # find-1's boxes on every page (24 drawn pages: 196 of 229 answers paired, 174 with Indra's); OCR_FLAT=indra keeps Indra's on level ones, for tests
    if mine is not None:
        boxes = mine
    if not len(boxes):
        return s, [], False, 0
    h = float(np.median(boxes[:, 3] - boxes[:, 1]))
    r = Rules(s.w, h, s.fine if s.fine is not s.w else None)
    s.rules, s.h = r, h
    for t in r.tables:  # writing the finder passed over, one cell at a time
        add = [
            b
            for q, *_ in t
            if not any(
                min(q[2], b[2]) - max(q[0], b[0]) > 0.3 * min(q[2] - q[0], b[2] - b[0])
                and min(q[3], b[3]) - max(q[1], b[1]) > 0.3 * min(q[3] - q[1], b[3] - b[1])
                for b in boxes
            )
            and (b := inked(r.ink, q, h))
        ]
        if add:
            boxes = np.concatenate([boxes, np.float32(add)])
    keep = []  # one-letter boxes are one answer
    for b in boxes:
        x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not any(q[0] < x < q[2] and q[1] - 0.2 * h < y < q[3] + 0.2 * h for q, _ in r.combs):
            keep.append(b)
    if r.ticks:  # a box beside a word is read as a bracket or a letter: the boxes are known now, so they go
        same = s.w is s.g
        s.g = wipe(s.g, r.ticks, h)
        s.w = s.g if same else wipe(s.w, r.ticks, h)
        r.ink = wipe(r.ink, r.ticks, h, 0)
    n = len(keep)
    boxes = np.float32(
        [*keep, *[[q[0] + 0.1 * h, q[1] + 0.1 * h, q[2] - 0.1 * h, q[3] - 0.1 * h, 1.0] for q, _ in r.combs]]
    )
    for read in (
        lambda: ocr.pieces(s.g, boxes),
        lambda: ocr.read(s, boxes),
    ):  # the cleaned page is asked only if the photographed one shows no Fidel
        segs = read()
        eth = sum(g.gated or g.ours for g in segs)
        ok = eth >= 2 or eth and eth >= 0.3 * sum(bool(g.text) for g in segs)
        if ok:
            break
    if not ok and mine is None:
        return None
    ocr.wide = True
    segs = ocr.read(s, boxes)  # it is an Ethiopic page: now every line is looked at for Fidel
    if r.combs:  # their walls look like strokes, so they are read without them as well

        class Bare:
            pass

        e = Bare()
        e.g = e.w = np.where(r.ink > 0, s.w, 255).astype(np.uint8)
        for i, x in enumerate(ocr.read(e, boxes[n:])):
            if x.conf > segs[n + i].conf:
                segs[n + i] = x
    for g, (q, k) in zip(segs[n:], r.combs):
        g.comb = k
        g.text = "".join(g.text.split())
    ocr.said, ocr.given = kept
    combs = segs[n:]
    segs = (
        ocr.settle(
            segs[:n],
            [
                t
                for t in ocr.theirs(s, said, gray.shape[::-1])
                if not any(min(t.x1, c.x1) > max(t.x0, c.x0) and c.y0 - 0.3 * h < t.cy < c.y1 + 0.3 * h for c in combs)
            ],
            s,
        )
        + combs
    )
    segs = mixed(ocr, s, [q for g in segs if (q := off_line(g, s, r, h))], r, h)
    two = twins.find(segs, r, h)
    if two and (over := twins.across(segs, two.x, h)):
        segs = [g for g in segs if not any(g is o for o in over)] + ocr.read(
            s,
            [
                [*b, 1.0]
                for g in over
                for q in ([g.x0, g.y0, two.x, g.y1], [two.x, g.y0, g.x1, g.y1])
                if (b := layout.trim(r.ink, q))
            ],
        )
    form = not two and layout.is_form(segs, r)
    walls(segs, r, h)
    segs = layout.split(ocr, s, segs, r, h, form=form)
    eth = [g for g in segs if g.ours]
    segs = more(ocr, s, apart(ocr, s, segs, r, h), r, h) if form else segs
    out = []
    for g in segs:
        if (
            layout.LEADER.search(g.text) and (r.write or not g.fixed) and len("".join(g.text.split())) == len(g.sure)
        ):  # a line to write on, read as dashes
            t = layout.LEADER.sub(lambda m: "\0" * len(m.group()), g.text)
            g.sure = [v for c, v in zip("".join(t.split()), g.sure) if c != "\0"]
            g.text = " ".join(t.replace("\0", " ").split())
            if not g.text:
                continue
        if g.conf < UNREAD and not (g.fixed and any(c.isalpha() for c in g.text)):
            g.text, g.sure = "", []
        if not g.text and (
            g.x1 - g.x0 < 1.1 * h
            or g.h < 0.45 * h
            or g.y0 < 0.4 * h
            or g.x0 < 0.3 * h
            or g.y1 > s.g.shape[0] - 0.4 * h
            or any(q[0] <= (g.x0 + g.x1) / 2 <= q[2] and q[1] <= g.cy <= q[3] for q in s.pics)
        ):
            continue  # a speck, the edge of the sheet or a portrait is not unread writing
        if g.text and not g.fixed and not any(c.isalnum() for c in g.text) and g.conf < 0.8:
            continue
        out.append(g)
    second.figures(ocr, s, out, h)
    out = second.frame(out, s, r, h)
    put = lambda v: layout.compose(ocr, v, r, (s.g.shape[1], s.g.shape[0]), h, s.pics)
    if two and (two := twins.find(out, r, h)):
        blocks, form = twins.compose(two, lambda v: put(v)[0], h), False  # the same text in two languages side by side
    else:
        blocks, form = put(out)
    bare(blocks, s, h)
    return s, blocks, form, len(eth)


def exact(ocr, p):
    """A PDF page whose own text is sound: Indra has put the letters on their lines, we only sort them into questions and tables."""
    g, (boxes, rec, vertical) = ocr.seen, ocr.given
    segs = [
        Seg(b, t, c, [(k[0], k[1]) for k in toks if isinstance(k[0], str)], None, any(map(is_eth, t)))
        for b, (t, c, toks) in zip(boxes, rec)
        if t.strip()
    ]
    if vertical or sum(s.eth for s in segs) < 2:
        return None

    class Same:
        M, up, shape = np.eye(3), None, None

    class Up:
        rotation, skew = 0, 0

    segs = ocr.settle(segs, ocr.theirs(Same, Up, g.shape[::-1]))
    h = float(np.median([s.h for s in segs]))
    w, _ = picture.white(g)
    r = Rules(w, h)
    walls(segs, r, h)
    segs = layout.split_exact(segs, r, h, layout.is_form(segs, r))
    return layout.compose(ocr, segs, r, (g.shape[1], g.shape[0]), h, typed=True)[0]


def off_line(g, s, r, h):
    """A piece without the dashes of a line to write on. The ink itself must be flat: writing nobody could read is as tall as a letter."""
    if not any(g.y0 < y < g.y1 + 0.3 * h and min(x1, g.x1) > max(x0, g.x0) - h for x0, x1, y in r.write):
        return g
    if not any(c.isalnum() for c in g.text):
        c = s.w[int(max(0, g.y0 + 0.1 * g.h)) : int(g.y1 - 0.1 * g.h) + 1, int(max(0, g.x0)) : int(g.x1) + 1] < INK
        y = np.flatnonzero(c.any(1))
        return None if not len(y) or y[-1] - y[0] < 0.3 * h else g
    if not g.fixed or g.rtl or not g.toks:
        return g
    k = [(c, x) for c, x in g.toks]
    a, b = len(g.text) - len(g.text.lstrip("-_ ")), len(g.text.rstrip("-_ "))
    if not a and b == len(g.text):
        return g
    n = len("".join(g.text[:a].split()))
    m = len("".join(g.text[a:b].split()))
    j, out = 0, []
    for c, x in k:
        if c.strip():
            j += 1
        if n < j <= n + m:
            out.append((c, x))
    if a:
        g.box[0] = max(g.x0, out[0][1] - 0.5 * h)
    if b < len(g.text):
        g.box[2] = min(g.x1, max(x for _, x in out) + 0.5 * h)
    g.text, g.sure, g.toks = g.text[a:b], g.sure[n : n + m], out
    return g


def mixed(ocr, s, segs, r, h):
    """ "Address - ክልል------ክፍለ ከተማ------": Indra found this line and spelled its Amharic in Latin letters, "Address - NAA--". A line it was
    not sure of is looked at piece by piece. With Fidel in one of them, by the rule every line goes by, the line is ours; else it stays."""
    jobs, new = [], []
    for i, g in enumerate(segs):
        if not g.fixed or g.rtl or g.conf >= 0.9 or not g.toks or getattr(g, "comb", 0):
            continue
        e = [g.x0, *sorted(x for x in layout.cuts(g, r, h) if g.x0 < x < g.x1), g.x1]
        q = [b for a, z in zip(e, e[1:]) if (b := layout.trim(r.ink, [a, g.y0, z, g.y1])) and b[2] - b[0] > 0.5 * h]
        if q:
            jobs.append((i, len(new), len(q)))
            new += q
    got = ocr.read(s, [[*b, 1.0] for b in new])
    out = list(segs)
    for i, a, m in jobs:
        g = segs[i]
        p = got[a : a + m]
        if any(sum(map(is_eth, x.text)) > 1 and x.conf > g.conf for x in p):
            g.fixed = False
            if m == 1:
                out[i] = p[0]
    return out


def walls(segs, r, h):
    """A line that runs through table walls is cut there."""
    for g in segs:
        for t in r.tables:
            w = {
                round(c[0][i])
                for c in t
                for i in (0, 2)
                if c[0][1] < g.cy < c[0][3] and g.x0 + 0.3 * h < c[0][i] < g.x1 - 0.3 * h
            }
            if w:
                g.wall = sorted(w)


def theirs(p):
    """Indra's own page as blocks: its lines, its order, its layout classes, its tables."""
    out, used = [], set()
    for b in p.blocks:
        x0, y0, x1, y1 = b["bbox"]
        v = []
        for i, l in enumerate(p.lines):
            if (
                i not in used
                and x0 - 2 <= (l.box[0] + l.box[2]) / 2 <= x1 + 2
                and y0 - 2 <= (l.box[1] + l.box[3]) / 2 <= y1 + 2
                and (l.text in b["text"].split("\n"))
            ):
                used.add(i)
                v.append(Seg(l.box, l.text, l.conf))
        k = b["label"]
        if k == "Picture":
            out.append(dict(type="picture", box=b["bbox"], runs=[]))
            continue
        if not v:
            continue
        if k == "Table" and len(v) > 1:
            first, t = layout.loose_table(v)
            out += [dict(type="text", box=s.box, runs=[layout.run(s)]) for s in first] + [t]
            continue
        out.append(
            dict(
                type="heading" if k == "Section-Header" else "margin" if k.startswith("Page-") else "text",
                box=b["bbox"],
                runs=[layout.run(s) for s in v],
            )
        )
    for i, l in enumerate(p.lines):
        if i not in used:
            out.append(dict(type="text", box=l.box, runs=[layout.run(Seg(l.box, l.text, l.conf))]))
    return out


def runs(b):
    """Every read piece of a block, in the order it is said."""
    if b["type"] == "field":
        return b["number"] + b["label"] + b["second"] + b["answer"] + [r for o in b["options"] for r in o["runs"]]
    if b["type"] == "table":
        return [r for c in b["cells"] for r in c["runs"]]
    return b["runs"]


def page(ocr, gray, amharic=True, turn=True):
    """dict(blocks, way, picture, M, ...). way: 'papers' (ours) or 'indra' (its own path; also for pages with no Amharic)."""
    t = time.perf_counter()
    ocr.wide = False
    ocr.again = bool(amharic)
    if amharic and ocr.gate is not None:
        v = ours(ocr, gray, turn)
        if v:
            s, blocks, form, eth = v
            return dict(
                way="papers",
                blocks=blocks,
                form=form,
                picture=s.g,
                M=s.M,
                up=s.up,
                shape=s.shape,
                turn=s.turn,
                skew=s.skew,
                cut=s.cut,
                cleaned=s.did,
                seconds=time.perf_counter() - t,
                markdown=None,
            )
        ocr.wide = False
        p = EthiopicOCR.__call__(ocr, gray, turn)
    else:
        p = published(ocr, gray, turn)
    g = np.ascontiguousarray(np.rot90(gray, -(p.rotation // 90))) if p.rotation else gray
    h, w = gray.shape
    M = np.float64(
        {
            0: np.eye(3),
            90: [[0, -1, h - 1], [1, 0, 0], [0, 0, 1]],
            180: [[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1]],
            270: [[0, 1, 0], [-1, 0, w - 1], [0, 0, 1]],
        }[p.rotation]
    )
    return dict(
        way="indra",
        blocks=theirs(p),
        form=False,
        picture=g,
        M=M,
        turn=p.rotation,
        skew=p.skew,
        cut=False,
        cleaned=[],
        seconds=time.perf_counter() - t,
        markdown=p.markdown,
    )


def published(ocr, gray, turn=True):
    """Indra as published, with the same loaded models: the gate is set aside for this one page."""
    g, ocr.gate = ocr.gate, None
    try:
        return OrtOCR.__call__(ocr, gray, turn)
    finally:
        ocr.gate = g
