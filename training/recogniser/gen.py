"""Endless synthetic Amharic lines, cut and scaled exactly as Indra cuts them at run time.

python -m training.recogniser.gen sheet OUT.png [n]     a contact sheet to look at
python -m training.recogniser.gen serve DIR WORKERS     keep DIR stocked with training shards
"""

import os
import random
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

cv2.setNumThreads(1)
from indra_ocr.rec_preproc import crop_line  # Indra's own crop rule

from training.recogniser.damage import bend, ink, paper, noise, rules, scan, sensor, stamp
from training.recogniser.wear import copier, old
from training.recogniser.straight import straight
from training.recogniser import forms
from training.recogniser.draw import EM, Fonts, Letters, Words, dot_matrix, hand_line, print_line
from training.recogniser.model import vocab
from training.recogniser.text import Text

from training.config import META

HEIGHT = int(os.environ.get("OCR_HEIGHT", "32"))
MAXW = 1600 * HEIGHT // 32


def seen(x, clean, b, s):
    """How well the finished crop still shows the clean words, all along the line: correlation, blurred a little."""
    c = crop_line((255 - clean * 255).astype(np.uint8), [v / s for v in b], height=HEIGHT, max_width=MAXW, dark=False)
    if c.shape != x.shape:
        c = cv2.resize(c, (x.shape[1], x.shape[0]))
    u, v = (cv2.GaussianBlur(k, (0, 0), HEIGHT / 32) for k in (x, c))
    u, v = u - cv2.blur(u, (2 * HEIGHT + 1, 2 * HEIGHT + 1)), v - cv2.blur(v, (2 * HEIGHT + 1, 2 * HEIGHT + 1))
    q = float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-6))
    # And its worst stretch, a word long: a label must not name words the damage has buried, or the reader learns to invent.
    f = lambda k: np.convolve(k.sum(0), np.ones(3 * HEIGHT // 2), "same")
    uv, uu, vv = f(u * v), f(u * u), f(v * v)
    m = vv > 0.35 * np.median(vv[vv > 0.05 * vv.max()]) if vv.max() > 0 else vv > 0
    worst = float(np.quantile((uv / (np.sqrt(np.maximum(uu * vv, 0)) + 1e-6))[m], 0.02)) if m.any() else 0.0
    return q if worst >= 0.35 else min(q, worst)


class Gen:
    LEGIBLE = 0.5
    # what drew a line, kept with it so training can weigh or leave out a kind
    PRINT, DOTS, FORM_PRINT, FORM_HAND, LETTERS, HANDFONT, PEN = range(7)
    WORN = float(os.environ.get("OCR_WORN", ".35"))  # share of lines off a twisted, copied or old sheet
    LONG, FAIR = 0.5, 0.4  # of handwritten lines: whole lines of a page, and clean scans
    WRITTEN = 0.5  # of forms filled in by hand: with one person's real words, but for numbers and dates; the rest keep the rare letters
    FORMS = 0.3  # share of lines that come off a form
    SLIPS = float(
        os.environ.get("OCR_SLIPS", "0")
    )  # share off till slips, receipt books and identity cards (slips.py); 0: none, and every line as before
    CONTRACTS = float(
        os.environ.get("OCR_CONTRACTS", "0")
    )  # share off typed agreements photographed in a stapled bundle (contracts.py); 0: none

    def __init__(self, seed):
        self.chars = vocab(META)
        self.id = {c: i + 1 for i, c in enumerate(self.chars)}
        self.r, self.rng = random.Random(seed), np.random.default_rng(seed)
        self.T, self.F, self.L = Text(self.chars, seed), Fonts(self.chars), Letters()
        self.W = Words()
        self.prev, self.audit, self.free = np.zeros((EM * 3, 600), np.float32), None, False
        self.slips, self.pale = (
            __import__("training.recogniser.slips", fromlist=["Slips"]).Slips(self) if self.SLIPS else None,
            None,
        )
        self.contracts, self.after = (
            __import__("training.recogniser.contracts", fromlist=["Contracts"]).Contracts(self, seed)
            if self.CONTRACTS
            else None,
            None,
        )

    def hand(self, t):
        modes, w = (["letters", "handfont", "pen"], [5, 2, 3]) if self.L else (["handfont", "pen"], [3, 5])
        m = self.r.choices(modes, w)[0]
        self.src = {"letters": self.LETTERS, "handfont": self.HANDFONT, "pen": self.PEN}[m]
        return hand_line(self.F, self.L, t, self.r, self.rng, m)

    def form(self):
        """A form's line, printed and filled in; self.frame holds the boxes and blanks, which are not text."""
        r, parts, said, inked = self.r, [], [], False
        typed, size = r.random() < 0.22, r.uniform(0.6, 1.0)
        rule = r.choice(["line", "line", "dots", "none", "box"])
        who = (
            r.choice(self.W.people) if self.W and r.random() < self.WRITTEN else None
        )  # this form is filled in with one person's real words
        for kind, t in forms.line(self.T):
            t = self.T.clean(t)
            if kind not in "tb" and not t:
                return None
            if kind == "b":  # a blank nobody filled in
                a = np.zeros((EM * 3, int(EM * r.uniform(1.5, 9))), np.float32)
                f = np.zeros(a.shape, np.uint8)
                W = a.shape[1]
                k = r.random()
                if k < 0.4:
                    cv2.line(f, (4, int(EM * 2.1)), (W - 4, int(EM * 2.1)), 255, r.choice([1, 2, 3]))
                elif k < 0.65:
                    [cv2.circle(f, (q, int(EM * 2.05)), 2, 255, -1, cv2.LINE_AA) for q in range(4, W, r.randint(7, 13))]
                elif k < 0.85:
                    q = r.randint(10, 18)
                    [
                        cv2.line(f, (x, int(EM * 1.6)), (x + q - 5, int(EM * 1.6)), 255, 3) for x in range(2, W - q, q)
                    ]  # typed hyphens
                parts.append((a, f.astype(np.float32) / 255))
                continue
            if kind == "t":
                a = np.zeros((EM * 3, int(EM * 1.1)), np.float32)
                f = np.zeros_like(a, np.uint8)
                n = int(EM * r.uniform(0.5, 0.75))
                y = EM * 2 - n
                if r.random() < 0.8:
                    cv2.rectangle(f, (8, y), (8 + n, y + n), 255, r.choice([2, 3, 4]))
                else:
                    cv2.circle(f, (8 + n // 2, y + n // 2), n // 2, 255, 3, cv2.LINE_AA)
                if r.random() < 0.4:
                    q = (
                        [(6, y + n // 2), (6 + n // 2, y + n), (14 + n, y - 8)]
                        if r.random() < 0.6
                        else [(4, y - 4), (12 + n, y + n + 4)]
                    )
                    cv2.polylines(f, [np.array(q, np.int32)], False, 255, r.choice([3, 4, 5]), cv2.LINE_AA)
                parts.append((a, f.astype(np.float32) / 255))
                continue
            if kind == "c":  # one letter to a box
                w, cells = int(EM * r.uniform(1, 1.35)), []
                for c in t:
                    a = self.hand(c) if not typed else print_line(self.F, c, r)
                    if a is None:
                        return None
                    x = np.nonzero(a.max(0) > 0.3)[0]
                    if not len(x):
                        return None
                    a = a[:, x[0] : x[-1] + 1]
                    m = np.zeros((EM * 3, w), np.float32)
                    s = min(1, (w - 10) / a.shape[1])
                    b = cv2.resize(a, None, fx=s, fy=1, interpolation=cv2.INTER_AREA) if s < 1 else a
                    o = max(0, (w - b.shape[1]) // 2 + r.randint(-3, 3))
                    b = b[:, : w - o]
                    m[:, o : o + b.shape[1]] = b
                    cells.append(m)
                a = np.concatenate(cells, 1)
                f = np.zeros(a.shape, np.uint8)
                for i in range(len(t) + 1):
                    cv2.line(
                        f,
                        (min(a.shape[1] - 1, i * w), int(EM * 0.95)),
                        (min(a.shape[1] - 1, i * w), int(EM * 2.35)),
                        255,
                        2,
                    )
                for y in (0.95, 2.35):
                    cv2.line(f, (0, int(EM * y)), (a.shape[1], int(EM * y)), 255, 2)
                parts.append((a, f.astype(np.float32) / 255))
                said.append(t)
                inked |= not typed
                continue
            if kind == "h" and not typed and who is not None and not any(c.isdigit() for c in t):
                a, t = self.W.answer(who, r)
            else:
                a = self.hand(t) if kind == "h" and not typed else print_line(self.F, t, r)
            if a is None:
                return None
            x = np.nonzero(a.max(0) > 0.3)[0]
            if not len(x):
                return None
            a = a[:, x[0] : x[-1] + 1]
            if kind == "p" and size < 0.97:  # the form's own print is often smaller than the writing
                q = cv2.resize(a, None, fx=size, fy=size, interpolation=cv2.INTER_AREA)
                a = np.zeros((EM * 3, q.shape[1]), np.float32)
                y = int(EM * 2 * (1 - size))
                a[y : y + q.shape[0]] = q[: EM * 3 - y]
            g = r.randint(8, 30)
            a = np.pad(a, ((0, 0), (g, g if kind == "p" else r.randint(10, 160))))
            f = np.zeros(a.shape, np.uint8)
            if kind == "h":
                inked |= not typed
                y = int(EM * r.uniform(2.05, 2.3))
                W = a.shape[1]
                if rule == "line":
                    cv2.line(f, (0, y), (W, y), 255, r.choice([1, 2, 3]))
                elif rule == "dots":
                    for q in range(0, W, r.randint(6, 13)):
                        cv2.circle(f, (q, y), r.choice([1, 2]), 255, -1, cv2.LINE_AA)
                elif rule == "box":
                    cv2.rectangle(f, (1, int(EM * 0.8)), (W - 2, int(EM * 2.45)), 255, 2)
            parts.append((a, f.astype(np.float32) / 255))
            said.append(t)
        self.frame = np.concatenate([f for _, f in parts], 1)
        return np.concatenate([a for a, _ in parts], 1), " ".join(said), inked

    def long(self, t):
        """Half the handwritten lines run from margin to margin, 40 to 64 characters, as on a written page."""
        r = self.r
        if r.random() < self.LONG:
            n = r.randint(34, 62)
            while len(t) < n:
                t = self.T.clean(
                    t + r.choice([" ", " ", " ", " ", "። ", "፣ ", "፡፡ ", " ፤ ", "፥ "]) + self.T.prose(3, 9)
                )
            if len(t) > 66:
                t = t[:66].rsplit(" ", 1)[0]
        return self.hand(t), t

    def line(self):
        """(ink coverage, text, was it written by hand)"""
        self.pale, self.slip = None, bool(self.slips) and self.r.random() < self.SLIPS
        self.after = None
        if self.slip:
            return self.slips.line()
        if self.contracts and self.r.random() < self.CONTRACTS:
            return self.contracts.line()
        r, k = self.r, self.r.random()
        self.frame = None
        if self.r.random() < self.FORMS:
            got = self.form()
            self.src = self.FORM_HAND if got and got[2] else self.FORM_PRINT
            return got
        if k < 0.05:  # a form: printed question, handwritten answer
            a, b = self.T.field()
            a, b = self.T.clean(a), self.T.clean(b)
            if not a or not b:
                return None
            p, h = print_line(self.F, a, r), self.hand(b)
            if p is None or h is None:
                return None
            s = r.uniform(0.55, 0.95)
            q = cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            c = np.zeros_like(h[:, :1]).repeat(q.shape[1], 1)
            y = int(EM * 2 * (1 - s))
            n = min(q.shape[0], c.shape[0] - y)
            c[y : y + n] = q[:n]
            self.src = self.FORM_HAND
            return np.concatenate([c, h], 1), f"{a} {b}", True
        t = self.T.line()
        if k < 0.42:
            return (*self.long(t), True)  # with the forms' answers, about as much handwriting as print
        a = print_line(self.F, t, r)
        self.src = self.PRINT
        if a is not None and r.random() < 0.05:
            a = dot_matrix(a, r)
            self.src = self.DOTS
        return a, t, False

    def sample(self):
        r, rng = self.r, self.rng
        while True:
            got = self.line()
            if got is None or got[0] is None:
                continue
            a, text, hand = got
            frame, more = (
                self.frame,
                self.slips.more if self.slip else [],
            )  # more: the line's ink before it faded, and other lines' ink; never drawn
            if r.random() < 0.6:
                hard = r.random() < self.WORN and not self.after
                if frame is None:
                    a = bend(a, r, rng, hard)
                else:
                    a, frame, *more = np.moveaxis(bend(np.dstack([a, frame, *more]), r, rng, hard), 2, 0)
            e = more[0] if more else a  # the box goes round the whole line, also where its print has faded
            ys, xs = np.nonzero(e.max(1) > 0.35)[0], np.nonzero(e.max(0) > 0.35)[0]
            if len(ys) < 6 or len(xs) < 4:
                continue
            box = [int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1]
            # Keep the words and one line's reach around them: the crop sees no further.
            m = int((box[3] - box[1]) * 0.75) + 8
            y0, y1, x0, x1 = (
                max(0, box[1] - m),
                min(a.shape[0], box[3] + m),
                max(0, box[0] - m),
                min(a.shape[1], box[2] + m),
            )
            if frame is not None:
                frame = frame[y0:y1, x0:x1]
            more = [e[y0:y1, x0:x1] for e in more]
            a, box = a[y0:y1, x0:x1], [box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0]
            H, W = a.shape
            clean = a
            fair = hand and frame is None and r.random() < self.FAIR
            a = (
                np.clip(a * (1 + noise(rng, H, W, r.uniform(2, 9)) * r.uniform(0.05, 0.22)), 0, 1)
                if fair
                else ink(a, r, rng, hand)
            )
            base = r.choice([255, 255, 252, 248]) if fair else r.choice([255, 250, 245, 238, 225, 210, 190, 165])
            p = np.full((H, W), base, np.float32) if fair else paper(H, W, r, rng, base)
            if frame is not None:
                p = p - frame * r.uniform(40, 190)
            elif r.random() < (0.15 if fair else 0.42 if hand else 0.15):
                p = rules(p, box, r)
            if r.random() < 0.07 and not fair:
                p = stamp(p, box, r, rng)
            nb = np.tile(self.prev, (H // self.prev.shape[0] + 1, W // self.prev.shape[1] + 1))[:H, :W]
            if r.random() < 0.1:
                p -= cv2.GaussianBlur(nb[:, ::-1], (0, 0), r.uniform(1, 4)) * r.uniform(8, 32)  # show-through
            if r.random() < 0.3:  # the lines above and below reach in
                h, g = box[3] - box[1], r.uniform(0.98, 1.35)
                e = np.zeros((H, W), np.float32)
                for d in (int(h * g), -int(h * g)):
                    if r.random() < 0.7:
                        e = np.maximum(
                            e,
                            np.roll(nb, d, 0)
                            * (np.arange(H)[:, None] * np.sign(d) > (box[3] - 3 if d > 0 else -box[1] - 3)),
                        )
                p -= e * r.uniform(90, 200)
            tone = r.choice([0, 10, 25, 45, 70, 95]) if hand else r.choice([0, 0, 0, 15, 40, 80])
            if base - tone < 95:
                tone = max(0, base - 95)
            if self.pale:
                tone = base - self.pale  # pale print on a card
            g = p * (1 - a) + np.minimum(p, tone) * a
            if r.random() < 0.06:  # crossed out by a thin line, still readable
                y = int((box[1] + box[3]) / 2 + r.gauss(0, 5))
                cv2.line(g, (box[0], y), (box[2], y + r.randint(-6, 6)), float(tone), 1)
            for f in (old, copier):
                if r.random() < self.WORN * 0.6 and not self.after:
                    g = f(g.astype(np.float32), p.astype(np.float32), box, r, rng, r.uniform(0, 0.9))
            if self.after:
                g = self.after(g)  # what the camera did to this line; seen() judges the outcome
            self.prev = clean
            h = box[3] - box[1]
            g, s = scan(g, r, rng, h) if fair or self.after else sensor(g, r, rng, h, base - tone)
            h *= s
            j = lambda k: r.gauss(0, k) * h  # a detector's box is never exact
            b = [
                box[0] * s + j(0.09),
                box[1] * s + j(0.05) - abs(j(0.03)),
                box[2] * s + j(0.09),
                box[3] * s + j(0.05) + abs(j(0.03)),
            ]
            if self.slip:
                b = self.slips.nudge(b, box, s)
            if b[3] - b[1] < 5 or b[2] - b[0] < 3:
                continue
            x = crop_line(g, b, height=HEIGHT, max_width=MAXW)
            q = seen(x, clean, b, s)
            if self.after and not self.contracts.whole(x, clean, b, s, g.shape):
                q = 0.0  # one letter of it is buried or cut off
            if self.audit is not None:
                self.audit.append((q, x))
            if not q > self.LEGIBLE:
                continue
            cut = straight(g, b)
            y = crop_line(*cut, height=HEIGHT, max_width=MAXW)  # as the reader will be given it
            if not self.after or cut[0] is g or self.contracts.kept(y, clean, cut[1], g.shape):
                x = y  # but the first crop stays when levelling cut a letter off
            if self.slip and not self.slips.clear(x, frame, more, b, s, cut[1]):
                continue
            if not self.free:
                self.kind = "hand" if hand else "print"
            y = [self.id[c] for c in text if c in self.id]
            T = (x.shape[1] + 3) // (HEIGHT // 8)
            if self.free:
                return (x * 255).astype(np.uint8), [], text
            if len(y) != len(text) or T < len(y) + sum(u == v for u, v in zip(y, y[1:])) + 1 or x.shape[1] >= MAXW:
                continue
            return (x * 255).astype(np.uint8), y, text


def pack(rows):
    """One shard: pixels end to end, with widths and labels."""
    ln = np.array([len(y) for _, y in rows], np.int32)
    return dict(
        px=np.concatenate([x for x, _ in rows], 1),
        w=np.array([x.shape[1] for x, _ in rows], np.int32),
        y=np.concatenate([np.array(y, np.int32) for _, y in rows]),
        n=ln,
    )


def serve(d, k, workers, keep=48, size=1024):
    g, i = Gen(int(time.time()) * 100 + k), 0
    while True:
        while len([f for f in os.listdir(d) if f.endswith(".npz")]) >= keep:
            time.sleep(0.5)
        rows, src = [], []
        for _ in range(size):
            rows.append(g.sample()[:2])
            src.append(g.src)
        t = f"{d}/.{k}-{i}"
        with open(t, "wb") as f:
            np.savez(f, **pack(rows), s=np.array(src, np.uint8))
        os.rename(t, f"{d}/{time.time():.3f}-{k}.npz")
        i += 1


if __name__ == "__main__":
    if sys.argv[1] == "gate":  # the lines nearest the gate, either side
        g = Gen(9)
        g.audit = []
        for _ in range(500):
            g.sample()
        a = sorted(g.audit, key=lambda t: t[0])
        q = np.array([t[0] for t in a])
        print(
            "quantiles",
            np.quantile(q, [0, 0.02, 0.05, 0.1, 0.25, 0.5]).round(2),
            "refused",
            int((~(q > g.LEGIBLE)).sum()),
            "of",
            len(q),
        )
        a = [t for t in a if 0.1 < t[0] < 0.62][:: max(1, sum(0.1 < t[0] < 0.62 for t in a) // 26)]
        im = np.full((len(a) * 38, 760), 128, np.uint8)
        for i, (v, x) in enumerate(a):
            x = 255 - (x[:, :690] * 255).astype(np.uint8)
            im[i * 38 : i * 38 + 32, 60 : 60 + x.shape[1]] = x
            cv2.putText(im, f"{v:.2f}", (4, i * 38 + 22), 0, 0.5, 255, 1)
        cv2.imwrite(sys.argv[2], cv2.resize(im, None, fx=1.6, fy=1.6, interpolation=cv2.INTER_CUBIC))
    elif sys.argv[1] == "sheet":
        n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
        g, rows, t = Gen(int(sys.argv[4]) if len(sys.argv) > 4 else 3), [], time.time()
        for _ in range(n):
            rows.append(g.sample())
        print(
            f"{(time.time() - t) / n * 1000:.1f} ms a line;",
            len(g.F.eth),
            "Ethiopic fonts,",
            len(g.F.hand),
            "handwriting,",
            len(g.F.lat),
            "Latin",
        )
        W = 760
        im = np.full((n * (HEIGHT + 6), W), 128, np.uint8)
        for i, (x, _, t) in enumerate(rows):
            x = 255 - x[:, :W]
            im[i * (HEIGHT + 6) : i * (HEIGHT + 6) + HEIGHT, : x.shape[1]] = x
        cv2.imwrite(sys.argv[2], cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
        print("\n".join(t for *_, t in rows[:n]))
    else:
        import multiprocessing as mp

        os.makedirs(sys.argv[2], exist_ok=True)
        ps = [mp.Process(target=serve, args=(sys.argv[2], k, int(sys.argv[3]))) for k in range(int(sys.argv[3]))]
        [p.start() for p in ps]
        [p.join() for p in ps]
