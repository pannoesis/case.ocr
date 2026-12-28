"""Published boxes first, always; the new finder only adds what they left out, and only on a page that is surely Amharic.

  merge(pub, new, state) -> (boxes, what): the published boxes in their order, then the added ones. what: "same", "wider" or "added"
      state of each published box: True read as Amharic, False read in another language or as figures, None no words came out of it
  amharic(readings) -> (sure or not, sure Amharic letters, their share of the page)
  Finding: Indra with the Amharic reader and, on Amharic pages, this finder. A folder without det_ethiopic.onnx, or a page that is not surely
  Amharic, runs the very code it ran before.
      page.finder   what was done, in words ("" where nothing was accepted as Amharic)
      page.aside    what was found and is not among the lines: dict(box, text, conf, why), boxes on the page like its lines'. Nothing is dropped unsaid.

No published box with words in it is dropped, moved or shrunk, and one in another language is not even widened or read again. An Amharic
one may be widened where the line clearly goes on; if the wider reading is not at least as good, the published box and reading stay. A box
nothing could be read from (two rows at once, a speck) does not stand in the way of a new line, and goes only when boxes with words hold all of it.
A line in another language comes out with its published box and words: an added box that would change it is set aside.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from targets import strips

FILE = "det_ethiopic.onnx"
LEAST = (
    0.6  # a new box surer than this may be added; chosen with least.py on the validation pages, for each finder anew
)
LETTER = 0.6  # line heights: less than this left over is no letter
# Chosen on the validation papers and on damaged frozen pages (evidence.py), never on the pages of the tests.
ENOUGH, SHARE = 10, 0.1  # a page is Amharic from so many sure letters, and so large a part of all that was read
MOST = 150  # so many new boxes are read on one page, the surest; a screen or a cloth under the writing gives a thousand


def merge(pub, new, state, letter=LETTER, least=LEAST):
    pub, new = np.float32(pub).reshape(-1, 5), np.float32(new).reshape(-1, 5)
    new = new[new[:, 4] >= least]
    out, what = [b.copy() for b in pub], ["same"] * len(pub)
    n = len(pub)
    ours = [q is not False for q in state]
    H = lambda b: max(1.0, float(b[3] - b[1]))
    lies = lambda a, b: min(a[3], b[3]) - max(a[1], b[1]) > 0.4 * min(H(a), H(b))
    near = lambda a, b: 0.6 < H(a) / H(b) < 1.7 and abs(a[1] + a[3] - b[1] - b[3]) / 2 < 0.3 * max(H(a), H(b))
    empty = [j for j in range(n) if state[j] is None]
    for b in sorted(new, key=lambda b: -b[4] * min(b[2] - b[0], 12 * H(b))):
        h = H(b)
        on = [
            j
            for j, a in enumerate(out)
            if min(a[2], b[2]) > max(a[0], b[0]) and lies(a, b) and (j >= n or state[j] is not None or near(a, b))
        ]
        if any(
            min(out[i][2], out[j][2]) - max(out[i][0], out[j][0])
            > 0.3 * min(out[i][2] - out[i][0], out[j][2] - out[j][0])
            and not lies(out[i], out[j])
            for i in on
            for j in on
            if i < j
        ):
            continue  # it lies over two rows: not a line
        if (
            len(on) == 1
            and on[0] < n
            and ours[on[0]]
            and what[on[0]] == "same"
            and H(out[on[0]]) < 0.6 * h
            and out[on[0]][1] >= b[1] - 0.1 * h
            and out[on[0]][3] <= b[3] + 0.1 * h
        ):  # only a slice of the line's height was found
            a = out[on[0]]
            w = np.float32([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]), a[4]])
            if not hits(out, w, on + empty, 0.15):
                out[on[0]] = w
                what[on[0]] = "wider"
                continue
        free = [(float(b[0]), float(b[2]))]
        for j in on:
            a = out[j]
            free = [q for x, y in free for q in ((x, min(y, float(a[0]))), (max(x, float(a[2])), y)) if q[1] > q[0]]
        for x, y in free:
            if y - x < letter * h:
                continue
            side = [
                j
                for j in on
                if j < n and ours[j] and near(out[j], b) and (abs(out[j][2] - x) < 1 or abs(out[j][0] - y) < 1)
            ]
            if side:
                j = min(side, key=lambda j: abs(out[j][1] - b[1]))
                a = out[j]
                w = np.float32([min(a[0], x), min(a[1], b[1]), max(a[2], y), max(a[3], b[3]), a[4]])
                if not hits(out, w, [j, *empty], 0.3):
                    out[j] = w
                    what[j] = "wider"
                    continue
            if hits(out, (x, b[1], y, b[3]), empty, 0.45):
                continue
            out.append(np.float32([x, b[1], y, b[3], b[4]]))
            what.append("added")
    return np.float32(out).reshape(-1, 5), what


def held(boxes, state, words):
    """Published boxes without words of which boxes with words now hold nine tenths: their ink has been read."""
    out = []
    for j, q in enumerate(state):
        if q is not None or words[j]:
            continue
        x0, y0, x1, y1 = boxes[j][:4]
        m = np.zeros((16, 48), bool)
        X, Y = x0 + (np.arange(48) + 0.5) / 48 * (x1 - x0), y0 + (np.arange(16) + 0.5) / 16 * (y1 - y0)
        for i, b in enumerate(boxes):
            if words[i] and i != j:
                m |= ((Y > b[1]) & (Y < b[3]))[:, None] & ((X > b[0]) & (X < b[2]))[None]
        if (
            m[:, m.any(0)].any()
            and m.any(0).mean() > 0.9
            and m.any(1).mean()
            > (0.6 if y1 - y0 > 1.5 * np.median([b[3] - b[1] for b, w in zip(boxes, words) if w]) else 0.9)
        ):
            out.append(j)
    return out


def hits(out, b, skip, part):
    return any(
        j not in skip
        and (min(a[2], b[2]) - max(a[0], b[0])) > 0
        and min(a[3], b[3]) - max(a[1], b[1]) > part * min(a[3] - a[1], b[3] - b[1])
        for j, a in enumerate(out)
    )


def look(run, gray, long_side, adaptive=True):
    """The new finder on a page: boxes in page pixels, pictures. Small print is looked at again larger, by Indra's own rule."""
    from indra_ocr import pipeline as I
    from indra_ocr.det_post import page_to_input

    def at(side):
        x, s = page_to_input(gray, side)
        o = run(x[None, None])[0]
        return strips(o)[0], s, o[3] if len(o) > 3 else None

    b, s, pic = at(long_side)
    if adaptive and len(b) >= 8 and (h := float(np.median(b[:, 3] - b[:, 1]))) < I.ADAPTIVE_MIN_H:
        side = int(min(I.ADAPTIVE_MAX_SIDE, long_side * I.ADAPTIVE_TARGET_H / max(h, 1.0))) // 32 * 32
        if side > long_side:
            b, s, pic = at(side)
    if len(b):
        b[:, :4] /= s
        b[:, [0, 2]] = b[:, [0, 2]].clip(0, gray.shape[1])
        b[:, [1, 3]] = b[:, [1, 3]].clip(0, gray.shape[0])
        b = b[(b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)]
    return b, (I.picture_boxes(pic, s, gray.shape) if pic is not None else np.zeros((0, 4), np.float32))


def amharic(rec):
    """Is this page surely Amharic? One line taken for Amharic is no proof: on a spoiled page of any language a few specks are read so, short
    and unsure. So the letters are counted, each for as much as its reading was surer than the least that passes for one."""
    from ethiopic import Tokens, count_ethiopic

    worth = lambda c: min(1.0, max(0.0, (c - 0.5) / 0.3))
    n = sum(count_ethiopic(r[0]) * worth(r[1]) for r in rec if isinstance(r[2], Tokens))
    rest = sum(alnum(r[0]) - count_ethiopic(r[0]) for r in rec)
    share = n / max(1.0, n + rest)
    return n >= ENOUGH and share >= SHARE, round(n, 1), round(share, 3)


def alnum(s):
    return sum(c.isalnum() for c in s)


def make(Base=None):
    from ethiopic import EthiopicOCR, Tokens, count_ethiopic
    from indra_ocr import pipeline as I
    from indra_ocr.rtl import is_rtl

    Base = Base or EthiopicOCR

    class Finding(Base):
        finder = None

        def __init__(self, d, threads=4, **kw):
            super().__init__(d, threads=threads, **kw)
            if self.gate is not None and os.path.exists(f"{d}/{FILE}"):
                import onnxruntime as ort

                o = ort.SessionOptions()
                o.intra_op_num_threads, o.inter_op_num_threads, o.enable_cpu_mem_arena = threads, 1, False
                self.finder = ort.InferenceSession(
                    f"{d}/{FILE}", o, providers=kw.get("providers") or ["CPUExecutionProvider"]
                )

        # While a page is put together with added boxes: its direction and the cuts of its published lines, decided by the published lines alone.
        _way, _cuts = None, {}
        _page_rtl = property(lambda self: self._rtl if self._way is None else self._way, lambda self, _: None)

        def gutter_cuts(self, boxes, rec):
            c = super().gutter_cuts(boxes, rec)
            return [self._cuts.get(id(r), x) for r, x in zip(rec, c)] if self._cuts else c

        def detect_all(self, gray):
            self._sheet = gray
            return super().detect_all(gray)

        def assemble(self, wh, boxes, rec, t, vertical=False, pictures=None):
            """Here the published boxes are read, and nothing is put together yet: the one place where the page's language is known."""
            sheet, self._sheet, self.found = getattr(self, "_sheet", None), None, None
            both, out, note = boxes, rec, dict(did="", aside=[])
            if (
                self.finder is not None
                and sheet is not None
                and not vertical
                and any(isinstance(r[2], Tokens) for r in rec)
            ):
                both, out, note = self.add(
                    sheet,
                    boxes,
                    rec,
                    lambda g: look(lambda x: self.finder.run(None, {"x": x})[0], g, self.long_side, self.adaptive)[0],
                )
                if note["ran"]:
                    self.found = note
            try:
                p = super().assemble(wh, both, out, t, vertical=vertical, pictures=pictures)
            finally:
                self._way, self._cuts = None, {}
            p.finder, p.aside, self._wh = note["did"], note["aside"], wh
            return p

        def _read(self, *a, **k):
            p = super()._read(*a, **k)
            if p.skew:  # back on the page as it was before it was straightened, like its lines
                for x in getattr(p, "aside", []):
                    x["box"] = I.unrotate_box(x["box"], p.skew, self._wh)
            return p

        def add(self, sheet, boxes, rec, find):
            """(boxes, readings, note): the published ones and what find(sheet) shows beside them, as they go into the page."""
            yes, n, share = amharic(rec)
            note = dict(
                ran=yes,
                letters=n,
                share=share,
                what=["same"] * len(boxes),
                aside=[],
                did=f"not run: {n:g} sure Amharic letters, {100 * share:.0f}% of the page",
            )
            if not yes:
                return boxes, rec, note
            state = [True if isinstance(r[2], Tokens) else False if r[0].strip() else None for r in rec]
            n = len(boxes)
            both, what = merge(boxes, find(sheet), state)
            ix = [i for i, w in enumerate(what) if w != "same"]
            aside, unread = note["aside"], ("", 0.0, [])
            put = lambda b, r, why: aside.append(
                dict(box=[round(float(v), 1) for v in b[:4]], text=r[0].strip(), conf=round(float(r[1]), 3), why=why)
            )

            def doubt(r):
                x = r[0].strip()
                return (
                    "nothing could be read here"
                    if not x
                    else ""
                    if isinstance(r[2], Tokens)
                    else "one sign or a mark, perhaps dirt"
                    if alnum(x) < 2
                    else "read unsurely"
                    if r[1] < 0.6
                    else ""
                )

            if len(ix) > MOST:
                ix.sort(
                    key=lambda i: (
                        what[i] == "added",
                        -both[i][4] * min(both[i][2] - both[i][0], 12 * (both[i][3] - both[i][1])),
                    )
                )
                rest, ix = ix[MOST:], sorted(ix[:MOST])
                for i in rest:
                    put(both[i], unread, f"not read: more than {MOST} new boxes on this page")
            again = self.recognize(sheet, both[ix]) if ix else []
            B, R, kind, piece = list(boxes), list(rec), ["same"] * n, []
            for i, r in zip(ix, again):
                b = both[i]
                if what[i] == "added":
                    piece.append((b, r))
                    continue
                if state[i] is None:  # no words came out of the published box
                    if why := doubt(r):
                        put(b, r, why)
                    else:
                        B[i], R[i], kind[i] = b, r, "wider"
                    continue
                a, w = rec[i], boxes[i]
                if isinstance(r[2], Tokens) and r[1] >= a[1] - 0.05 and count_ethiopic(r[0]) >= count_ethiopic(a[0]):
                    B[i], R[i], kind[i] = b, r, "wider"
                    continue
                h = b[3] - b[1]
                q = [
                    np.float32([x, b[1], y, b[3], b[4]]) for x, y in ((b[0], w[0]), (w[2], b[2])) if y - x > LETTER * h
                ]  # the wider one reads worse: the published stays, and what it left out is a piece of its own
                if q:
                    piece += zip(q, self.recognize(sheet, np.float32(q)))
            for b, r in piece:
                if why := doubt(r):
                    put(b, r, why)
                else:
                    B.append(b)
                    R.append(r)
                    kind.append("added")
            B = np.float32(B).reshape(-1, 5)
            B, R, kind = self.others(boxes, rec, B, R, kind, aside)
            gone = set(held(B, state + [True] * (len(B) - n), [bool(r[0].strip()) for r in R]))
            keep = [i for i in range(len(B)) if i not in gone]
            note.update(
                what=[kind[i] for i in keep],
                did=f"{kind.count('added')} lines added, {kind.count('wider')} widened, {len(aside)} places set aside",
            )
            return B[keep], [R[i] for i in keep], note

        def lines(self, boxes, rec):
            """The lines as OrtOCR.assemble cuts and tidies them, before their order: [(box, text)]."""
            b, r = [], []
            for q, (_, conf, toks), at in zip(boxes, rec, self.gutter_cuts(boxes, rec)):
                for bx, tx, tk in self.split_line(q, toks, I.SPLIT_GAP, at):
                    b.append(bx)
                    r.append((tx, conf, tk))
            b, r = I.tidy_lines(np.array(b, np.float32).reshape(-1, 4), r, self._page_rtl, self.vocab.index.get(" "))
            return [(tuple(round(float(v), 1) for v in q), x[0]) for q, x in zip(b, r)]

        def others(self, boxes, rec, B, R, kind, aside):
            """Whatever would change a line that is not Amharic is taken back: Indra joins a list mark to the line beside it, whoever found the mark.
            Only a published mark alone ("1.") may join the Amharic line it numbers."""
            self._was = {}
            c = [c for r in rec for c in getattr(r[2], "published", r)[0] if c.isalpha()]
            self._way = sum(map(is_rtl, c)) > len(c) / 2
            self._cuts = {id(r): c for r, c in zip(rec, super().gutter_cuts(boxes, rec)) if r[2]}
            n = len(boxes)
            was = [l for l in self.lines(boxes, rec) if l[1].strip() and not count_ethiopic(l[1])]
            mark = lambda s: s in I.BULLETS or I.ENUMERATOR.fullmatch(s)
            while True:
                now = self.lines(B, R)
                have = set(now)
                new = [i for i in range(len(B)) if kind[i] != "same"]
                lost = [
                    l
                    for l in was
                    if l not in have
                    and not (
                        mark(l[1].strip())
                        and any(
                            t.startswith(l[1].strip() + " ")
                            and count_ethiopic(t)
                            and b[0] <= l[0][0]
                            and b[2] >= l[0][2]
                            and b[1] <= l[0][1]
                            and b[3] >= l[0][3]
                            for b, t in now
                        )
                    )
                ]
                if not lost or not new:
                    return B, R, kind
                near = [
                    i
                    for i in new
                    if any(
                        min(B[i][3], b[3]) > max(B[i][1], b[1])
                        and max(B[i][0] - b[2], b[0] - B[i][2]) < 3 * max(B[i][3] - B[i][1], b[3] - b[1])
                        for b, _ in lost
                    )
                ] or new
                for i in near:
                    aside.append(
                        dict(
                            box=[round(float(v), 1) for v in B[i][:4]],
                            text=R[i][0].strip(),
                            conf=round(float(R[i][1]), 3),
                            why="it would change a line in another language",
                        )
                    )
                for i in (i for i in near if i < n):
                    B[i], R[i], kind[i] = boxes[i], rec[i], "same"
                keep = [i for i in range(len(B)) if i < n or i not in near]
                B, R, kind = B[keep], [R[i] for i in keep], [kind[i] for i in keep]

    return Finding
