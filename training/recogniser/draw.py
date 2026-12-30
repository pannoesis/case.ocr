"""Draw one line of text as ink coverage (0..1), in one writer's or one machine's hand.

print    a typeset line
handfont a handwriting font, every letter placed and bent on its own
pen      any font reduced to its centre line and written again with a pen
letters  real handwritten letters (data/letters.npz) set side by side
"""

import glob
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from training.config import DATA

EM = 64
HAND = ("GeezHandwriting", "Tint", "Fantuwua", "Goffer", "Adwa-Reg")
ODD = (
    "GeezDigital",
    "ketefa",
    "Semayawi",
    "kiros",
    "Dire_Dawa",
    "GOFA",
    "Zelan",
    "Distort",
    "Black",
    "AbbaGarima",
    "Goffer",
    "Gothic",
    "Neteru",
)
eth = lambda c: 0x1200 <= ord(c) <= 0x139F


def _font(path, size):
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


ALIKE = {
    "A0TesfaUnicode": "0DOo©°º⁰₀",
    "Adwa-Regular": "0ዐ",
    "Selam Regular": "0O",
    "Tera-Regular": "0ዐ",
    "ketefa": "0Oo",
    "Semayawi": "0Ooጏጐጓ",
    "Jegena-zamaric": "ዐ",
    "Loga ": "ዐ",
    "WaldbaYebse": "ዐ",
    "Addis-Sans": "ቇቈቋቘቛጏጐጓ",
}


class Fonts:
    """Which font can draw which characters; a missing glyph is never drawn with a label."""

    def __init__(self, chars):
        self.f, self.g, self.sk = {}, {}, {}
        paths = sorted(
            glob.glob(f"{DATA}/fonts/*.[to]tf") + glob.glob("/usr/share/fonts/truetype/noto/Noto*Ethiopic*.ttf")
        )
        cache, self.has = f"{DATA}/coverage.json", {}
        known = json.load(open(cache)) if os.path.exists(cache) else {}
        lat = [
            p
            for p in glob.glob("/usr/share/fonts/truetype/**/*.ttf", recursive=True)
            if any(
                k in p
                for k in (
                    "dejavu/",
                    "liberation",
                    "ubuntu/",
                    "freefont",
                    "crosextra",
                    "lato/Lato-Reg",
                    "open-sans/OpenSans-Reg",
                    "Courier",
                )
            )
            and not any(k in p for k in ("Symbol", "Math", "Dingbat"))
        ][:60]
        new = False
        for p in paths + lat:
            if p not in known:
                known[p], new = self._cover(p, chars), True
            # Square noughts look like empty tick boxes, and letters drawn alike cannot carry different labels.
            self.has[p] = set(known[p]) - set(next((v for k, v in ALIKE.items() if k in p), ""))
        if new:
            t = f"{cache}.{os.getpid()}"
            json.dump(known, open(t, "w"), ensure_ascii=False)
            os.replace(t, cache)
        self.eth = [p for p in paths if sum(eth(c) for c in self.has[p]) > 200]
        self.lat = [p for p in lat if sum(c.isascii() for c in self.has[p]) > 85]
        n = lambda p: os.path.basename(p)
        self.hand = [p for p in self.eth if any(k in n(p) for k in HAND)] or self.eth
        self.whole = [
            p for p in self.eth if not any(k in n(p) for k in ODD)
        ] or self.eth  # fonts whose strokes survive as a centre line
        self.weight = [0.25 if any(k in n(p) for k in ODD) else 1.0 for p in self.eth]

    @staticmethod
    def _cover(p, chars):
        try:
            f = _font(p, 40)
            draw = lambda c: (lambda m: (m.size, bytes(m)))(f.getmask(c, "L"))
            miss = {draw(c) for c in ("\U0010fffe", "\uffff", "\u0378")}
            out = []
            for c in chars:
                if len(c) != 1:
                    continue
                if c == " ":
                    out.append(c)
                    continue
                m = draw(c)
                if m not in miss and m[0][0] and any(m[1]):
                    out.append(c)
            # A font that draws many letters alike has placeholders, not letters.
            e = [draw(c) for c in out if eth(c)]
            return out if len(set(e)) > 0.93 * len(e) else [c for c in out if not eth(c)]
        except Exception:
            return []

    def font(self, p, s):
        k = (p, s)
        if k not in self.f:
            if len(self.f) > 400:
                self.f.clear()
            self.f[k] = _font(p, s)
        return self.f[k]

    def pick(self, text, r, pool=None):
        need = {c for c in text if c != " " and not c.isascii()}
        for _ in range(12):
            p = r.choice(pool) if pool else r.choices(self.eth, self.weight)[0]
            if need <= self.has[p]:
                break
        else:
            ok = [p for p in (self.whole if pool else self.eth) if need <= self.has[p]]
            if not ok:
                return None, None
            p = r.choice(ok)
        rest = {c for c in text if c != " "} - need
        if rest <= self.has[p] and r.random() < 0.75:
            return p, p
        ok = [q for q in self.lat if rest <= self.has[q]]
        return p, r.choice(ok) if ok else None

    def glyph(self, p, c):
        """(mask at EM px, x offset, y offset from the baseline, advance)"""
        k = (p, c)
        if k not in self.g:
            if len(self.g) > 60000:
                self.g.clear()
            f = self.font(p, EM)
            x0, y0, x1, y1 = f.getbbox(c, anchor="ls")
            w, h = max(1, x1 - x0), max(1, y1 - y0)
            im = Image.new("L", (w + 4, h + 4))
            ImageDraw.Draw(im).text((2 - x0, 2 - y0), c, 255, font=f, anchor="ls")
            self.g[k] = (np.asarray(im, np.float32) / 255, x0 - 2, y0 - 2, f.getlength(c))
        return self.g[k]

    def strokes(self, p, c):
        k = (p, c)
        if k not in self.sk:
            m, x, y, a = self.glyph(p, c)
            self.sk[k] = (
                [s + (x, y) for s in trace(thin(cv2.copyMakeBorder((m > 0.5).astype(np.uint8), 1, 1, 1, 1, 0)))],
                a,
            )
        return self.sk[k]


class Words:
    """Whole words as people wrote them, by writer: data/words.npy and words.json from training/labels/words.py. Joins and rhythm no drawing has."""

    def __init__(self, path=f"{DATA}/words"):
        self.d = {}
        if os.path.exists(path + ".json"):
            self.buf = np.load(path + ".npy", mmap_mode="r")  # shared between the workers
            for who, t, o, h, w, y in json.load(open(path + ".json")):
                self.d.setdefault(who, []).append((t, o, h, w, y))
            self.d = {k: v for k, v in self.d.items() if len(v) > 4}
        self.people = sorted(self.d)

    def __bool__(self):
        return bool(self.d)

    def answer(self, who, r):
        """(ink, text): one to four of this writer's words, set as they stood on their own lines."""
        v = r.sample(self.d[who], min(len(self.d[who]), r.choice([1, 1, 2, 2, 3, 4])))
        s, gap = r.uniform(0.8, 1.15), r.uniform(0.25, 0.8) * EM
        cv, x = (
            np.zeros((EM * 3, int(sum(w for *_, w, _ in v) * s + gap * len(v)) + 8 * len(v) + EM), np.uint8),
            EM * 0.3,
        )
        for t, o, h, w, y in v:
            m = (
                cv2.resize(
                    np.array(self.buf[o : o + h * w]).reshape(h, w),
                    None,
                    fx=s,
                    fy=s,
                    interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                ).astype(np.float32)
                / 255
            )
            top = EM * 2 + 4 + (y - 48) * s
            place(cv, m, x, min(max(top, 2), EM * 2.5 - m.shape[0]) + r.gauss(0, 1.5))
            x += m.shape[1] + gap * r.uniform(0.8, 1.25)
        return cv.astype(np.float32) / 255, " ".join(t for t, *_ in v)


# ---- centre lines
_N = np.array([[128, 1, 2], [64, 0, 4], [32, 16, 8]], np.float32)


def _luts():
    a, b = np.zeros(256, bool), np.zeros(256, bool)
    for v in range(256):
        n = [(v >> i) & 1 for i in range(8)]  # N NE E SE S SW W NW
        t = sum(n[i] == 0 and n[(i + 1) % 8] == 1 for i in range(8))
        if 2 <= sum(n) <= 6 and t == 1:
            a[v] = not (n[0] and n[2] and n[4]) and not (n[2] and n[4] and n[6])
            b[v] = not (n[0] and n[2] and n[6]) and not (n[0] and n[4] and n[6])
    return a, b


_A, _B = _luts()


def thin(m):
    """Zhang-Suen thinning."""
    m = m.copy()
    while True:
        n = 0
        for lut in (_A, _B):
            code = cv2.filter2D(m.astype(np.float32), -1, _N, borderType=cv2.BORDER_CONSTANT).astype(np.uint8)
            kill = lut[code] & (m > 0)
            n += int(kill.sum())
            m[kill] = 0
        if not n:
            return m


def trace(s):
    """A thin mask as polylines, cut at ends and junctions."""
    pts = {(int(x), int(y)) for y, x in zip(*np.nonzero(s))}
    nb = lambda p: [
        q
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
        if (q := (p[0] + d[0], p[1] + d[1])) in pts
    ]
    deg = {p: len(nb(p)) for p in pts}
    seen, out = set(), []

    def walk(p, q):
        line = [p, q]
        seen.add((p, q))
        seen.add((q, p))
        while deg[line[-1]] == 2:
            n = [x for x in nb(line[-1]) if x != line[-2] and (line[-1], x) not in seen]
            if not n:
                break
            seen.add((line[-1], n[0]))
            seen.add((n[0], line[-1]))
            line.append(n[0])
        return line

    for p in sorted(pts, key=lambda p: deg[p] == 2):
        if deg[p] == 0:
            out.append([p, p])
        for q in nb(p):
            if (p, q) not in seen:
                out.append(walk(p, q))
    # A short piece with a loose end is a hair of the thinning; one between two junctions holds a corner together.
    keep = [l for l in out if len(l) > 4 or len(out) < 3 or min(deg[l[0]], deg[l[-1]]) > 1]
    return [np.array(l, np.float32) for l in keep or out]


def smooth_noise(n, step, rng, amp):
    k = max(2, n // step + 2)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.normal(0, amp, k)).astype(np.float32)


class Pen:
    """One writer: slant, size, spacing, pressure, how round and how careless."""

    def __init__(self, r):
        self.slant, self.sx, self.sy = r.gauss(0.02, 0.16), r.uniform(0.75, 1.55), r.uniform(0.8, 1.1)
        self.w = r.choice([1.6, 2.2, 2.6, 3, 3, 3.6, 4.4, 5.5]) * r.uniform(0.85, 1.2)
        self.mess = r.choice([0.5, 0.8, 1.1, 1.5, 2.1])
        self.gap, self.space = r.uniform(-0.13, 0.16) * EM, r.uniform(0.28, 0.85) * EM
        self.drift, self.bounce = (
            r.gauss(0, 0.5) * EM,
            r.uniform(0.5, 3.4),
        )  # drift: over the whole line, up to a letter's height
        self.wave = r.uniform(0, 0.12) * EM, r.uniform(0.7, 3), r.uniform(0, 6)
        self.size = r.uniform(0.02, 0.13)
        self.round = r.choice([0, 0, 5, 9, 13, 17])  # how far corners melt into curves
        self.warp = r.choice([0, 1.5, 3, 4.5, 6])  # how far this hand bends a letter's shape
        if self.w > 3.8:
            self.warp, self.mess = (
                min(self.warp, 2.5),
                min(self.mess, 1.1),
            )  # a broad pen fills in what a loose hand bends
        self.habit = r.randrange(1 << 30)  # the same letter is bent much the same way each time
        self.steady = r.choice(
            [9, 14, 20, 28, 40]
        )  # how long a stroke runs before it wavers: most hands do not tremble
        self.own, self.forms = r.choice([0, 0.5, 0.8, 1, 1.4]), {}

    def form(self, c):
        """(width, height, lift) this writer gives a letter: some letters are always small and wide, others tall. A family shares it."""
        k = (ord(c) - 0x1200) // 8 if eth(c) else ord(c)
        if k not in self.forms:
            g = np.random.default_rng(self.habit + 7919 * (k + 1))
            a, b, d = g.normal(0, 1, 3) * self.own
            self.forms[k] = (
                float(np.clip(1 + 0.15 * a, 0.7, 1.45)),
                float(np.clip(1 + 0.13 * b - 0.03 * a, 0.65, 1.25)),
                float(np.clip(1.8 * d, -5, 5)),
            )
        return self.forms[k]


def bend_strokes(st, pen, c, rng):
    """A writer's own version of a letter: a smooth bend of the whole shape, mostly the same every time."""
    if not pen.warp or not st:
        return st
    h = np.random.default_rng(pen.habit + ord(c))
    a = 0.8 * h.normal(0, 1, (2, 3, 3)) + 0.5 * rng.normal(0, 1, (2, 3, 3))
    P = np.concatenate(st)
    lo, sz = P.min(0), np.maximum(P.max(0) - P.min(0), 8)
    out = []
    for q in st:
        u = np.clip((q - lo) / sz, 0, 1) * 2
        i = np.minimum(u.astype(int), 1)
        f = u - i
        w = lambda k: (
            (a[k, i[:, 1], i[:, 0]] * (1 - f[:, 0]) + a[k, i[:, 1], i[:, 0] + 1] * f[:, 0]) * (1 - f[:, 1])
            + (a[k, i[:, 1] + 1, i[:, 0]] * (1 - f[:, 0]) + a[k, i[:, 1] + 1, i[:, 0] + 1] * f[:, 0]) * f[:, 1]
        )
        out.append(q + np.stack([w(0), w(1)], 1).astype(np.float32) * pen.warp)
    return out


def melt(q, k):
    """Round a stroke's corners, ends kept in place."""
    if k < 3 or len(q) < 2 * k // 3:
        return q
    p = np.concatenate([np.repeat(q[:1], k // 2, 0), q, np.repeat(q[-1:], k // 2, 0)])
    return np.stack([np.convolve(p[:, i], np.ones(k) / k, "valid") for i in (0, 1)], 1).astype(np.float32)


def place(canvas, m, x, y):
    x, y = int(round(x)), int(round(y))
    H, W = canvas.shape
    a, b, c, d = max(0, y), min(H, y + m.shape[0]), max(0, x), min(W, x + m.shape[1])
    if a < b and c < d:
        t = canvas[a:b, c:d]
        np.maximum(t, (m[a - y : b - y, c - x : d - x] * 255).clip(0, 255).astype(np.uint8), out=t)


def hand_line(F, L, text, r, rng, mode):
    """Handwritten line; mode is handfont, pen or letters."""
    pf, lf = F.pick(text, r, F.hand if mode == "handfont" else F.whole)
    if pf is None or (lf is None and any(c.isascii() and c != " " for c in text)):
        return None
    pen, H, base = Pen(r), EM * 3, EM * 2
    cv = np.zeros((H, int(len(text) * EM * 2 + EM * 4)), np.uint8)  # 8-bit: OpenCV anti-aliases nothing else
    x, hand_id = EM * 1.0, L.writer(r) if L else None
    if mode == "letters":
        mine = [a[2] for v in L.d.values() for a in v if a[0] == hand_id]
        broad = float(np.median(mine)) if mine else r.choice(L.pens)
        pen.w = min(4.0, max(1.2, broad * 0.42 * EM))
        pen.size, pen.mess, pen.warp = (
            min(pen.size, 0.08),
            min(pen.mess, 0.8),
            min(pen.warp, 2),
        )  # letters nobody wrote are drawn with the same pen
    for c in text:
        if c == " ":
            x += pen.space * r.uniform(0.75, 1.3)
            continue
        k = 1 + r.gauss(0, pen.size)
        u = x / cv.shape[1]
        y = (
            base
            + np.clip(pen.drift, -EM, EM) * (u - 0.4)
            + pen.wave[0] * np.sin(6.28 * u * pen.wave[1] + pen.wave[2])
            + r.gauss(0, pen.bounce)
        )
        fx, fy, up = pen.form(c)
        y -= up
        sl, sx, sy = pen.slant + r.gauss(0, 0.035), pen.sx * k * fx * r.uniform(0.95, 1.05), pen.sy * k * fy
        real = L.get(c, r, hand_id, broad) if mode == "letters" else None
        p = pf if not c.isascii() or lf is None else lf
        if real is not None:
            _, _, gy, _ = F.glyph(p, c)  # a real letter sits where the printed one sits
            gh = F.glyph(p, c)[0].shape[0] - 4
            s = gh / real.shape[0] * sy
            m = cv2.resize(
                real,
                (max(3, int(real.shape[1] * s * sx / pen.sy)), max(3, int(real.shape[0] * s))),
                interpolation=cv2.INTER_AREA,
            )
            place(cv, m, x, y + (gy + 2) * sy)
            x += m.shape[1] + 4 + pen.gap + r.gauss(0, 1.5)
        elif mode == "pen" or mode == "letters":
            st, adv = F.strokes(p, c)
            st = bend_strokes(st, pen, c, rng)
            for s in st:
                q = melt(s, pen.round).copy()
                n = len(q)
                q[:, 0] += smooth_noise(n, pen.steady, rng, pen.mess)
                q[:, 1] += smooth_noise(n, pen.steady, rng, pen.mess)
                if n > 12:  # a hand overshoots and stops short
                    e = r.uniform(-2, 4) * pen.mess
                    d = q[-1] - q[-6]
                    q[-1] = q[-1] + d / (np.linalg.norm(d) + 1e-3) * max(0, e)
                q = q[::3] if n > 9 else q
                X = x + (q[:, 0] - q[:, 1] * sl) * sx
                Y = y + q[:, 1] * sy
                t = np.stack([X, Y], 1)
                w = pen.w * r.uniform(0.8, 1.2)
                cv2.polylines(
                    cv, [np.round(t * 16).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, 4
                )
            x += adv * sx + pen.gap + r.gauss(0, 1.8)
        else:
            m, gx, gy, adv = F.glyph(p, c)
            h, w = m.shape
            pad = int(abs(sl) * h) + 6
            M = np.float32([[sx, -sl * sx, pad + (sl * sx * h if sl > 0 else 0)], [r.gauss(0, 0.03), sy, 3]])
            out = cv2.warpAffine(m, M, (int(w * sx) + 2 * pad, int(h * sy) + 8))
            g = 2.2 * pen.mess
            if g > 1.3:
                src = np.float32([[0, 0], [out.shape[1], 0], [0, out.shape[0]]])
                out = cv2.warpAffine(
                    out,
                    cv2.getAffineTransform(src, src + rng.normal(0, g * 0.6, (3, 2)).astype(np.float32)),
                    out.shape[::-1],
                )
            place(cv, out, x + gx * sx - pad, y + gy * sy - 3)
            x += adv * sx + pen.gap + r.gauss(0, 1.5)
    cv = cv[:, : int(x + EM)].astype(np.float32) / 255
    if mode != "letters" and r.random() < 0.5:
        cv = elastic(cv, rng, r.uniform(0.5, 2.4), r.uniform(9, 26))
    return cv


def print_line(F, text, r):
    """Typeset line; wide or tight setting, two fonts when the first has no Latin."""
    pf, lf = F.pick(text, r)
    if pf is None or (lf is None and any(c.isascii() and c != " " for c in text)):
        return None
    H, base, track = EM * 3, EM * 2, r.choice([0, 0, 0, 0, r.uniform(-2.5, 0), r.uniform(1, 9), r.uniform(8, 26)])
    runs = []
    for c in text:
        p = pf if not c.isascii() or c == " " or lf is None else lf
        if runs and (runs[-1][0] == p or c == " ") and not track:
            runs[-1][1] += c
        else:
            runs.append([p, c])
    sp = r.uniform(0.8, 1.8)
    W = sum(F.font(p, EM).getlength(t) for p, t in runs) + track * len(text) + EM * (2 + text.count(" ")) + 60
    im = Image.new("L", (int(W), H))
    d = ImageDraw.Draw(im)
    x = EM * 0.8
    fake = r.choice([0, 0, 0, 0, 0, 1, 2])
    for p, t in runs:
        f = F.font(p, EM)
        for part in [t] if not track and sp < 1.15 else list(t):
            if part == " ":
                x += max(EM * 0.22, f.getlength(" ")) * sp + track
                continue
            d.text((x, base), part, 255, font=f, anchor="ls", stroke_width=fake)
            x += f.getlength(part) + track
    a = np.asarray(im, np.float32) / 255
    a = a[:, : int(min(a.shape[1], x + EM))]
    if r.random() < 0.16:  # italic
        s = r.uniform(0.1, 0.28)
        a = cv2.warpAffine(a, np.float32([[1, -s, s * base], [0, 1, 0]]), (a.shape[1] + 40, H))
    if r.random() < 0.3:  # condensed or wide setting
        a = cv2.resize(a, None, fx=r.uniform(0.68, 1.3), fy=1, interpolation=cv2.INTER_AREA)
    return a


def dot_matrix(a, r):
    s = r.choice([3, 4, 5])
    d = cv2.resize(a, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) > 0.42
    k = np.zeros((s, s), np.float32)
    cv2.circle(k, (s // 2, s // 2), max(1, s // 2), 1, -1)
    return np.kron(d.astype(np.float32), k)


def elastic(a, rng, amp, sigma):
    H, W = a.shape
    k = max(2, int(H / sigma)), max(2, int(W / sigma))
    dx, dy = (cv2.resize(rng.normal(0, amp, k).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for _ in "xy")
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(a, (X + dx).astype(np.float32), (Y + dy).astype(np.float32), cv2.INTER_LINEAR)


class Letters:
    """Real handwritten letters: {char: [mask, ...]} from data/letters.npz, with who wrote each."""

    def __init__(self, path=f"{DATA}/letters.npz"):
        self.d = {}
        if os.path.exists(path):
            z = np.load(path, allow_pickle=False)
            buf, off, wh, ch, who = z["buf"], z["off"], z["wh"], z["ch"], z["who"]
            for i in range(len(ch)):
                w, h = wh[i]
                m = buf[off[i] : off[i] + w * h].reshape(h, w)
                q = m.astype(np.float32) / 255
                edge = np.abs(np.diff(q, axis=0)).sum() + np.abs(np.diff(q, axis=1)).sum()
                self.d.setdefault(chr(ch[i]), []).append(
                    (int(who[i]), m, float(2.5 * q.sum() / max(edge, 1) / h))
                )  # the pen's width, in letter heights
        self.people = sorted({w for v in self.d.values() for w, *_ in v})
        self.pens = [b for v in self.d.values() for *_, b in v]

    def __bool__(self):
        return bool(self.d)

    def writer(self, r):
        return r.choice(self.people) if r.random() < 0.7 else None

    def get(self, c, r, who, pen):
        """This writer's own letter if there is one, else a stranger's drawn with a pen about as broad: one line, one pen."""
        v = self.d.get(c)
        if not v:
            return None
        own = [a for a in v if a[0] == who and abs(np.log(a[2] / pen)) < 0.35] if who is not None else []
        near = (
            own
            or [a for a in v if abs(np.log(a[2] / pen)) < 0.2]
            or sorted(v, key=lambda a: abs(np.log(a[2] / pen)))[:2]
        )
        return r.choice(near)[1].astype(np.float32) / 255
