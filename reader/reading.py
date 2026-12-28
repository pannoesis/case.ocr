"""Indra's pipeline with the Amharic reader, for papers: find the lines on a cleaned page, cut each line where a printed
question ends and a written answer begins, read every piece, and know how sure every letter is.

Published files are never touched. A page without Ethiopic lines goes back to Indra's own path, letter for letter. On a page with
some, every line in another language keeps the reading Indra as published gives it (theirs, settle): only Ethiopic lines are ours.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from ethiopic import EthiopicOCR, Tokens, mostly_ethiopic
from indra_ocr.line_mask import crop_lines
from indra_ocr.pipeline import DESKEW_MIN, ORIENT_MIN, VERTICAL, OrtOCR, estimate_skew, preview, rotate_page
from indra_ocr.rtl import has_rtl
import picture
import level

is_eth = lambda c: 0x1200 <= ord(c) <= 0x139F or 0x2D80 <= ord(c) <= 0x2DDF or 0xAB00 <= ord(c) <= 0xAB2F
COLON = ":፡፦፥"
SAME = int(os.environ.get("SAME", 1))  # a trial: 0 the new box, 1 Indra's, 2 both


class Tap:
    """A session that also keeps what it said, so each letter's own chance can be looked up afterwards."""

    def __init__(self, s, vocab):
        self.s, self.vocab, self.log = s, vocab, {}

    def get_outputs(self):
        return self.s.get_outputs()

    def run(self, outs, feeds):
        r = self.s.run(outs, feeds)
        for ids, p, n in zip(*r[:3]):
            ids, p = ids[:n], p[:n]
            keep = (ids != 0) & np.concatenate(([True], ids[1:] != ids[:-1]))
            c, q = [self.vocab.chars[i - 1] for i in ids[keep]], p[keep]
            self.log.setdefault("".join("".join(c).split()), []).append(
                [(x, float(v)) for t, v in zip(c, q) for x in t if not x.isspace()]
            )
        return r


class Told(Tap):
    """The Amharic reader with the Amharic letter model behind it (lm_ethiopic.npz in the model folder). What it hands on looks like the
    reader's own answer: the letters the two agree on, each on its step, the line as sure as the reader alone was, so the choice between
    this reading and Indra's stays what it was. Kept for spell(): how likely each letter is right."""

    def __init__(self, s, vocab, decoder):
        super().__init__(s, vocab)
        self.d = decoder
        assert decoder.chars[1:] == list(vocab.chars), "the letter model was made for another list of letters"

    def run(self, outs, feeds):
        ids, conf, n, *more = self.s.run([*outs[:3], "blank", "topv", "topi"], feeds)
        ids, conf = ids.copy(), conf.copy()
        for i, t in enumerate(map(int, n)):
            c, at, p, sure = self.d.path(*(m[i, :t] for m in more))
            ids[i, :t] = 0
            ids[i, at] = c
            conf[i, at] = sure
            c = [(x, float(q)) for a, q in zip(c, p) for x in self.vocab.chars[a - 1] if not x.isspace()]
            self.log.setdefault("".join(x for x, _ in c), []).append(c)
        return [ids, conf, n]


def spell(taps, key, conf):
    """The chance of every letter of a reading. The same words may stand on the page twice: the one with this confidence is meant."""
    v = [q for t in taps for q in t.log.get(key, []) if len(q) == len(key)]
    return [x for _, x in min(v, key=lambda q: abs(float(np.mean([x for _, x in q])) - conf))] if key and v else None


class Once(OrtOCR):
    """Indra as published and our own way look at the same picture. What both ask is worked out once a page."""

    known = {}

    def _detect_at(self, gray, long_side):
        k = id(gray), long_side
        if k not in self.known:
            (b, s) = super()._detect_at(gray, long_side)
            self.known[k] = b.copy(), s, self._pic, gray  # the picture stays with it, so its number is not given away
        b, s, self._pic, _ = self.known[k]
        return b.copy(), s  # a copy: the caller scales it where it stands

    def recognize(self, gray, boxes, batch=64, vertical=False):
        k = id(gray), np.asarray(boxes).tobytes(), vertical
        if k not in self.known:
            self.known[k] = super().recognize(gray, boxes, batch, vertical), gray
        return list(self.known[k][0])


class Seg:
    """A piece of a line: where it is, what it says, how sure each letter is."""

    def __init__(self, box, text="", conf=0.0, toks=(), sure=None, eth=False):
        self.box, self.text, self.conf, self.toks, self.eth = (
            [float(v) for v in box[:4]],
            text,
            float(conf),
            list(toks),
            eth,
        )
        self.sure = sure if sure is not None else [conf] * len("".join(text.split()))
        self.role = ""
        self.fixed = False  # fixed: as Indra published reads it, never read again

    x0, y0, x1, y1 = (property(lambda s, i=i: s.box[i]) for i in range(4))
    h = property(lambda s: s.box[3] - s.box[1])
    cy = property(lambda s: (s.box[1] + s.box[3]) / 2)

    def join(self, o, sep=" "):
        """This piece and the next one on its line as one."""
        a, b = (x for x in (self, o))
        n = Seg(
            [min(a.x0, b.x0), min(a.y0, b.y0), max(a.x1, b.x1), max(a.y1, b.y1)],
            (a.text + sep + b.text).strip(),
            (a.conf * len(a.text) + b.conf * len(b.text)) / max(1, len(a.text) + len(b.text)),
            a.toks + b.toks,
            a.sure + [min(a.conf, b.conf)] * len(sep.strip()) + b.sure,
            a.eth or b.eth,
        )
        n.src, n.role, n.fixed = getattr(a, "src", None), a.role or b.role, a.fixed and b.fixed
        return n

    ours = property(lambda s: any(map(is_eth, s.text)))
    rtl = property(lambda s: has_rtl(s.text))

    def words(self):
        o, out = 0, []
        for w in self.text.split():  # a word is as sure as its weakest letter or figure; its punctuation does not count
            q = self.sure[o : o + len(w)]
            k = [v for c, v in zip(w, q) if c.isalnum()] or q or [self.conf]
            out.append((w, float(np.min(k))))
            o += len(w)
        return out


class Reader(EthiopicOCR, Once):
    finder = None

    def __init__(self, d, threads=4, **kw):
        super().__init__(d, threads=threads, **kw)
        self.taps, self.wide = [], False

        def tap(s, v):
            t = Tap(s, v)
            self.taps.append(t)
            if id(s) in self.lms:
                self.lms[id(t)] = self.lms.pop(id(s))
            return t

        self.rec = tap(self.rec, self.vocab)
        self.groups = {k: (tap(s, v), v) for k, (s, v) in self.groups.items()}
        if self.gate is None:
            return
        if os.path.exists(f"{d}/lm_ethiopic.npz"):
            from decode import Decoder

            told = Decoder(d)
            tell = lambda s, v: self.taps.append(Told(s, v, told)) or self.taps[-1]
        else:
            tell = tap
        self.reader.groups = {k: (tell(s, v), v) for k, (s, v) in self.reader.groups.items()}
        if os.path.exists(
            f"{d}/det_ethiopic.onnx"
        ):  # the line finder taught on damaged Amharic pages; a folder without it finds as Indra does
            import onnxruntime as ort

            o = ort.SessionOptions()
            o.intra_op_num_threads, o.inter_op_num_threads, o.enable_cpu_mem_arena = threads, 1, False
            self.finder = ort.InferenceSession(f"{d}/det_ethiopic.onnx", o, providers=["CPUExecutionProvider"])

    def detect(self, gray):
        self.seen = gray
        return super().detect(gray)

    def assemble(self, wh, boxes, rec, t, vertical=False, pictures=None):
        self.given = boxes, rec, vertical
        p = super().assemble(wh, boxes, rec, t, vertical=vertical, pictures=pictures)
        self.said = [(list(l.box), l.text, float(l.conf)) for l in p.lines], wh
        return p

    def fresh(self):
        """A new page: nothing known of the last one stays."""
        self.known.clear()
        for t in self.taps:
            t.log.clear()

    # ---- reading
    def recognize(self, gray, boxes, batch=64, vertical=False):
        """On an Ethiopic page (wide) the Amharic reader sees every line, also those with more figures or English than Fidel, which the gate
        keeps from it: "05/08/2016 ዓ.ም". Its reading counts with two letters of Fidel in it and if it is the surer one. No line in another
        script has passed that on the development pages; the gate's own rule stays as it is."""
        out = super().recognize(gray, boxes, batch, vertical)
        if self.gate is None or vertical or not self.wide or not len(boxes):
            return out
        gate = None
        for i, r in enumerate(OrtOCR.recognize(self.reader, gray, boxes, batch, vertical=True)):
            if isinstance(out[i][2], Tokens):
                continue
            n = sum(map(is_eth, r[0]))
            if n >= 2 and (r[1] > out[i][1] or sum(map(is_eth, out[i][0])) >= 2 and r[1] > out[i][1] - 0.1):
                out[i] = r
            elif (
                n == 1 and r[1] > 0.9 and sum(c.isalnum() for c in r[0]) > 2 and not any(c.isalpha() for c in out[i][0])
            ):  # "ት/018/16", published "+/018/16": one letter is enough where the gate is sure too
                gate = gate or self.ask(
                    crop_lines(gray, np.asarray(boxes)[:, :4], self.height, self.mask, pool=self.pool), batch
                )
                if gate[i] > self.sure:
                    out[i] = r
        return out

    def seg(self, b, r):
        text, conf, toks = r
        toks = [(self.vocab.chars[t[0] - 1] if not isinstance(t[0], str) else t[0], t[1]) for t in toks]
        return Seg(
            b,
            text,
            conf,
            toks,
            spell(self.taps, "".join(text.split()), conf),
            bool(text) and mostly_ethiopic(text, 0.3),
        )

    def pieces(self, g, boxes):
        """Read boxes on one picture: a Seg each, with the chance of every letter."""
        out = []
        for b, r in zip(boxes, self.recognize(g, np.float32(boxes).reshape(-1, len(boxes[0]) if len(boxes) else 5))):
            out.append(self.seg(b, r))
            out[-1].gated = isinstance(r[2], Tokens)
        return out

    def read(self, s, boxes):
        """Each box from the page as photographed, and again from the cleaned page where that was doubtful; the surer reading stays."""
        if not len(boxes):
            return []
        out = self.pieces(s.g, boxes)
        weak = [i for i, r in enumerate(out) if r.conf < 0.95] if s.w is not s.g else []
        if weak:
            for i, r in zip(weak, self.pieces(s.w, [boxes[i] for i in weak])):
                if r.conf > out[i].conf:
                    out[i] = r
        return out

    def theirs(self, s, page, wh):
        """The lines of the page as Indra published reads them, on our straightened sheet: its words, its confidence, its right-to-left order."""
        (lines, (w, h)), (boxes, rec, vertical) = self.said, self.given
        if vertical:
            return []
        W, H = wh
        K = np.float64(
            {
                0: np.eye(3),
                90: [[0, -1, H - 1], [1, 0, 0], [0, 0, 1]],
                180: [[-1, 0, W - 1], [0, -1, H - 1], [0, 0, 1]],
                270: [[0, 1, 0], [-1, 0, W - 1], [0, 0, 1]],
            }[page.rotation]
        )
        if page.skew:
            K = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), page.skew, 1.0), [0, 0, 1]]) @ K
        Z = s.M @ np.linalg.inv(K)
        at = lambda p: level.at(s.up, cv2.perspectiveTransform(np.float64([p]), Z)[0], s.shape)
        out = []
        q = at([[0, 0], [w, 0], [w, h], [0, h]])
        if q[1][0] - q[0][0] < 0.5 * abs(q[1][1] - q[0][1]) or q[3][1] <= q[0][1]:
            return []  # it took the sheet for turned another way: nothing to keep
        for (x0, y0, x1, y1), text, conf in lines:
            if not text.strip():
                continue
            x0, x1 = (
                min(x0, x1),
                max(x0, x1, min(x0, x1) + 1),
            )  # a dash cut off at a gap may come with its box inside out
            q = at([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            key = "".join(text.split())
            toks, sure, line = [], None, None
            for j, (b, (t, c, k)) in enumerate(
                zip(boxes, rec)
            ):  # its letters one by one, to cut between an English question and its answer
                if min(b[3], y1) - max(b[1], y0) < 0.5 * (y1 - y0) or min(b[2], x1) - max(b[0], x0) < 0.5 * (x1 - x0):
                    continue
                line = j
                if has_rtl(text):
                    break
                k = [(self.vocab.chars[v[0] - 1] if not isinstance(v[0], str) else v[0], v[1]) for v in k]
                k = [(d, x) for c_, x in k for d in c_]
                full = "".join(d for d, _ in k if not d.isspace())
                i = full.find(key)
                if i < 0 or not key:
                    continue
                n = -1
                e = spell(self.taps, full, c)
                sure = e and e[i : i + len(key)]
                for d, x in k:
                    n += not d.isspace()
                    if i <= n < i + len(key) and (toks or not d.isspace()):
                        toks.append((d, float(at([[x, (y0 + y1) / 2]])[0][0])))
                break
            g = Seg(
                [(q[0][0] + q[3][0]) / 2, (q[0][1] + q[1][1]) / 2, (q[1][0] + q[2][0]) / 2, (q[2][1] + q[3][1]) / 2],
                text,
                conf,
                toks,
                sure,
            )
            g.fixed, g.line = True, line
            out.append(g)
        return out

    def settle(self, segs, theirs, s=None):
        """Which lines are ours. A line that Indra found and that holds no Fidel by any reading is shown as Indra read it. Figures alone are
        no language: beside Amharic they are part of its line, and there the surer of the two readings stays."""
        part = lambda a, b: (
            max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
            * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
            / max(1.0, (a.x1 - a.x0) * a.h)
        )
        mine = [g for g in segs if g.ours]
        rest = [g for g in segs if not g.ours]
        keep = []
        for t in theirs:
            if sum(part(t, g) for g in mine) > 0.35:
                continue
            if t.ours:  # only Indra as published saw Fidel there
                if not any(part(t, g) > 0.35 for g in rest):
                    t.fixed = False
                    keep.append(t)
                continue
            t.figures = (
                not any(c.isalpha() for c in t.text)
                and any(min(t.y1, g.y1) - max(t.y0, g.y0) > 0.5 * min(t.h, g.h) for g in mine)
                and any(part(t, g) > 0.35 or part(g, t) > 0.35 for g in rest)
            )
            keep.append(t)
        whole = {t.line for t in keep if t.fixed and not t.figures and t.line is not None}
        surer = lambda t: (
            t.conf >= 0.9 and t.conf > 0.1 + max(g.conf for g in rest if part(t, g) > 0.35 or part(g, t) > 0.35)
        )  # our box took in a barcode or a rule, and the number was lost
        keep = [
            t for t in keep if not t.fixed or not t.figures or t.line in whole or surer(t)
        ]  # a line Indra cut in two is kept whole or not at all
        weak = [
            t for t in keep if t.fixed and t.conf < 0.55
        ]  # Indra itself hardly read it. Where the gate sees Fidel it is Amharic nobody could read, not another language
        if weak and s is not None:
            for t, p in zip(
                weak,
                self.ask(
                    crop_lines(s.g, np.float32([t.box for t in weak]), self.height, self.mask, pool=self.pool), 64
                ),
            ):
                t.fixed = p < 0.5
        mine = [
            g for g in mine if not any(t.fixed and part(g, t) > 0.6 and t.conf > g.conf for t in keep)
        ]  # a scrap of a line that Indra read whole, and surer
        out, bare = [], []
        for g in rest:
            v = sorted((t for t in keep if part(g, t) > 0.35 or part(t, g) > 0.6), key=lambda t: t.x0)
            if not v:
                out.append(g)
                continue
            for a, b in zip(
                [g.x0, *[t.x1 for t in v]], [*[t.x0 for t in v], g.x1]
            ):  # what Indra passed over beside its own line is read by itself
                if b - a > 0.8 * g.h:
                    bare.append([a, g.y0, b, g.y1, 1.0])
        return mine + out + (self.read(s, np.float32(bare)) if bare and s is not None else []) + keep

    # ---- finding
    again = False  # set for every page (paper.page): Indra as published is never asked twice

    def orientation(self, gray):
        """Which way up. Indra takes an unsure answer for "upright", and a page on its side is then lost. Here the unsure page is
        turned and asked about again: four answers that agree are trusted, else it stays as it lies."""
        p = self.orientation_probs(gray)
        if p is None:
            return 0
        k = int(p.argmax())
        if p[k] > ORIENT_MIN:
            return k
        if not self.again or p[4:].sum() >= 0.3:
            return 0
        q = (
            sum(
                np.roll(self.orientation_probs(np.ascontiguousarray(np.rot90(gray, t)))[:4] if t else p[:4], -t)
                for t in range(4)
            )
            / 4
        )
        k = int(q.argmax())
        return k if q[k] > 0.7 else 0

    def sheet(self, gray, turn=True):
        """The picture made flat, clean and upright. s.g to read, s.w cleaned, s.M from the picture given to s.g."""

        class S:
            pass

        s = S()
        g, k0 = picture.shrink(picture.dots(gray))
        keep = self.detect(g)
        g, M, s.cut = picture.flat(g, keep[:, :4])
        M = M @ np.diag([k0, k0, 1.0])
        w, s.did = picture.white(g)
        fine = picture.white(g, False)[0] if "grain removed" in s.did else w
        small = preview(w)
        a = estimate_skew(small, pool=self.pool)
        k = self.orientation(rotate_page(small, a) if abs(a) >= DESKEW_MIN else small) if turn else 0
        s.vertical = k == VERTICAL
        k = 0 if s.vertical else k
        if k:
            fine = np.ascontiguousarray(np.rot90(fine, -k))
            h, v = g.shape
            R = {1: [[0, -1, h - 1], [1, 0, 0]], 2: [[-1, 0, v - 1], [0, -1, h - 1]], 3: [[0, 1, 0], [-1, 0, v - 1]]}[k]
            same = w is g
            g = np.ascontiguousarray(np.rot90(g, -k))
            w = g if same else np.ascontiguousarray(np.rot90(w, -k))
            M = np.float64([*R, [0, 0, 1]]) @ M
            if k != 2:
                a = estimate_skew(preview(w), pool=self.pool)
        s.turn, s.skew = 90 * k, 0.0
        if abs(a) >= DESKEW_MIN:
            h, v = g.shape
            M = np.vstack([cv2.getRotationMatrix2D((v / 2, h / 2), a, 1.0), [0, 0, 1]]) @ M
            same = w is g
            g = rotate_page(g, a)
            w = g if same else rotate_page(w, a)
            fine = rotate_page(fine, a)
            s.skew = round(float(a), 2)
        s.up, s.shape = self.bent(g), g.shape  # lines that bow are made level here, once, so every box holds one line
        if s.up is not None:
            same, own = w is g, fine is w
            g = level.draw(s.up, g)
            w = g if same else level.draw(s.up, w)
            fine = w if own else level.draw(s.up, fine)
        s.g, s.w, s.M, s.fine = g, w, M, fine  # fine: with the grain, and with the thin rules that go when it goes
        return s

    def bent(self, g):
        """How the lines of this sheet bow: the finder for Amharic pages has followed each of them (targets.strips), a box forgets it.
        Indra's own finder was taught level bands only and does not follow a bend: without the new one the sheet stays as it is."""
        if self.finder is None:
            return None
        from indra_ocr.det_post import page_to_input
        from merge import strips

        x, k = page_to_input(g, self.long_side)
        return level.bends([e / k for e in strips(self.finder.run(None, {"x": x[None, None]})[0][0])[1]], g.shape)

    def own(self, s, boxes):
        """The lines as the finder for Amharic pages sees them, or None where the page is not surely Amharic: then Indra's lines stay. By itself
        it misses and joins fewer lines than Indra's finder or the two merged (lanes/finder, 192 unseen pages); a line only Indra's shows still
        counts if words come out of it. What Indra read in another language is kept by settle() as before."""
        from merge import ENOUGH, SHARE, look

        def fidel(g):
            return sum(map(is_eth, g.text)) if g.gated else 0

        first = self.pieces(s.g, boxes)
        sure = sum(g.gated or g.ours for g in first)
        new = look(lambda x: self.finder.run(None, {"x": x})[0], s.g, self.long_side)[0]
        if not len(new):
            return None
        if not (
            sure >= 2 or sure and sure >= 0.3 * sum(bool(g.text) for g in first)
        ):  # Indra's lines show no Fidel: these must show much
            seen = self.pieces(s.g, new)
            n = sum(fidel(g) * min(1.0, max(0.0, (g.conf - 0.5) / 0.3)) for g in seen)
            rest = sum(sum(c.isalnum() for c in g.text) - fidel(g) for g in seen)
            if n < ENOUGH or n < SHARE * (n + rest):
                return None
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        part = lambda i: np.clip(
            np.minimum(new[:, None, 2 + i], boxes[None, :, 2 + i]) - np.maximum(new[:, None, i], boxes[None, :, i]),
            0,
            None,
        )
        left = (part(0) * part(1)).sum(0) < 0.2 * area(boxes)
        for i, q in enumerate(new):  # the same line in both: the ends of the new box may trim a letter
            h = q[3] - q[1]
            same = [
                j
                for j, b in enumerate(boxes)
                if min(b[3], q[3]) - max(b[1], q[1]) > 0.6 * max(h, b[3] - b[1])
                and abs(b[0] - q[0]) < 0.6 * h
                and abs(b[2] - q[2]) < 0.6 * h
            ]
            if len(same) == 1 and SAME:
                b = boxes[same[0]]
                new[i, :4] = (
                    b[:4] if SAME == 1 else [min(b[0], q[0]), min(b[1], q[1]), max(b[2], q[2]), max(b[3], q[3])]
                )
        return np.concatenate(
            [
                new,
                *[
                    b[None]
                    for b, g, l in zip(boxes, first, left)
                    if l and g.conf >= 0.6 and sum(c.isalnum() for c in g.text) > 1
                ],
            ]
        ).astype(np.float32)

    def find(self, s):
        """Lines and pictures; what only the cleaned page or only the photographed one shows counts too."""
        a, s.pics = self.detect_all(s.g)
        if s.w is not s.g:
            b, pics = self.detect_all(s.w)
            s.pics = pics if len(pics) else s.pics
            wide = lambda q: float(((q[:, 2] - q[:, 0]) * q[:, 4]).sum()) if len(q) else 0.0
            if wide(b) > wide(a):
                a, b = b, a
            if len(a) and len(b):
                ix = np.clip(
                    np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None
                )
                iy = np.clip(
                    np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None
                )
                a = np.concatenate([a, b[(ix * iy).sum(0) < 0.2 * (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])]])
        return a
