"""Whole synthetic Ethiopian papers with exact truth, for the page-level test.

  python -m training.finder.pages make DIR [per_kind] [seed] [kinds]    pages as DIR/<kind>-<n>.png (as scanned or photographed), DIR/clean/ (the same page
                                         undamaged) and one .json each: every line's text and box
  python -m training.finder.pages show DIR OUT.png NAME...      pages with their truth boxes drawn, to look at

Every person, number and office here is invented, and every page says SPECIMEN outside its text lines.
Truth: a line is one run of words written in one go (a label, an answer, a cell). `marks` are stamps, photos,
signatures and the SPECIMEN mark: ink that is not a line, so nobody is blamed for finding or missing it.
"""

import json
import math
import os
import random
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

cv2.setNumThreads(1)
from training.recogniser.damage import ink, noise, paper, sensor
from training.recogniser.draw import EM, Fonts, Letters, dot_matrix, hand_line, print_line, thin
from training.recogniser.gen import META, seen
from indra_ocr.rec_preproc import crop_line
from training.recogniser.model import vocab
from training.recogniser.text import CARS, MONTHS, Text, geez, words

# Bilingual labels as real forms print them: Amharic, then the English beside or under it.
EN = {
    "ስም": "Name",
    "የአባት ስም": "Father's Name",
    "የአያት ስም": "Grandfather's Name",
    "ሙሉ ስም": "Full Name",
    "የእናት ስም": "Mother's Name",
    "ጾታ": "Sex",
    "ዜግነት": "Nationality",
    "የትውልድ ቀን": "Date of Birth",
    "የትውልድ ቦታ": "Place of Birth",
    "ክልል": "Region",
    "ዞን": "Zone",
    "ክፍለ ከተማ": "Sub City",
    "ወረዳ": "Woreda",
    "ቀበሌ": "Kebele",
    "የቤት ቁጥር": "House No.",
    "ስልክ ቁጥር": "Telephone",
    "ሥራ": "Occupation",
    "የተሰጠበት ቀን": "Date of Issue",
    "የሚያበቃበት ቀን": "Expiry Date",
    "ፊርማ": "Signature",
    "ቀን": "Date",
    "የፈቃድ ቁጥር": "Licence No.",
    "ደረጃ": "Grade",
    "የደም ዓይነት": "Blood Group",
    "የንግድ ስም": "Trade Name",
    "የግብር ከፋይ መለያ ቁጥር": "TIN",
    "የምዝገባ ቁጥር": "Registration No.",
    "የንግድ ዘርፍ": "Field of Business",
    "ካፒታል": "Capital",
    "አድራሻ": "Address",
    "የሒሳብ ቁጥር": "Account No.",
    "ቅርንጫፍ": "Branch",
    "የአስገቢው ስም": "Depositor",
    "የገንዘቡ መጠን": "Amount",
    "በፊደል": "In Words",
    "ምክንያት": "Reason",
    "የአደጋ ጊዜ ተጠሪ": "Emergency Contact",
    "ኢ-ሜይል": "E-mail",
    "የመታወቂያ ቁጥር": "ID No.",
    "የባለቤቱ ስም": "Owner's Name",
    "የወጪው ምክንያት": "Purpose",
    "ጠቅላላ ድምር": "Grand Total",
}
OFFICE = [
    "የምሳሌ ከተማ አስተዳደር|Misale City Administration",
    "የናሙና ክልል የንግድ ቢሮ|Namuna Region Trade Bureau",
    "የአብነት ትራንስፖርት ባለሥልጣን|Abinet Transport Authority",
    "የምሳሌ ከተማ የነዋሪዎች አገልግሎት|Misale Residents' Service Office",
    "ሙከራ የመኪና ጥገና ኃ/የተ/የግ/ማ|Mukera Auto Repair PLC",
]
BANK = ["ናሙና ባንክ አ.ማ|Namuna Bank S.C.", "ምሳሌ የቁጠባ ባንክ|Misale Savings Bank"]
GOODS = """የፊት መብራት|የኋላ መከላከያ|የሞተር ዘይት|ጎማ 185/65 R14|የፍሬን ሸራ|የጎን መስታወት|ራዲያተር|የቀለም ሥራ|የእጅ ዋጋ|ባትሪ 12V|ወረቀት A4|እስክሪብቶ|ስኳር|ዘይት 5 ሊትር|ሲሚንቶ|ብረት 12 ሚ.ሜ|ሳሙና|ሩዝ 25 ኪ.ግ""".split(
    "|"
)
UNITS = "ቁጥር ጥንድ ሊትር ኪ.ግ ሜትር ካርቶን".split()
CLAUSE = [
    "ከላይ የተገለጸው መረጃ ትክክለኛ መሆኑን በፊርማዬ አረጋግጣለሁ።",
    "ይህ ፈቃድ በየዓመቱ መታደስ አለበት።",
    "ይህን ካርድ የጠፋበት ሰው በአቅራቢያው ላለው ጽ/ቤት ማመልከት አለበት፡፡",
    "ይህ ደረሰኝ ያለ ማኅተምና ፊርማ ዋጋ የለውም።",
    "ማሳሰቢያ፡- ቅጹን በጥንቃቄና በሚነበብ ጽሑፍ ይሙሉ፡፡",
    "የሐሰት መረጃ መስጠት በሕግ ያስጠይቃል፤ ቅጹ በሁለት ቅጂ ይሞላል።",
]


TEXT = (
    "AbyssinicaSIL-Reg",
    "EthiopicAbay-Reg",
    "EthiopicSadiss",
    "NotoSansEthiopic-Reg",
    "NotoSerifEthiopic-Reg",
    "Shiromeda-Reg",
    "ShiromedaSerif",
    "WaldbaHiwua",
    "WaldbaJiret",
    "WaldbaYebse",
    "gfzemenu",
    "AdwaSans",
    "Tayitu",
    "typewriter",
)
HEAD = TEXT + ("Shiromeda-Bold", "Ethiopic-Bold", "Addis.ttf", "Jegena", "SurGraphics", "Entoto")


def trace(s):
    """draw.trace, except that the short pieces which join two strokes stay: without them every pen letter is broken
    at its corners (see trace_fix.png). Only a short piece with a loose end is a thinning spur."""
    pts = {(int(x), int(y)) for y, x in zip(*np.nonzero(s))}
    nb = lambda p: [
        q
        for d in ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
        if (q := (p[0] + d[0], p[1] + d[1])) in pts
    ]
    deg, seen, out = {p: len(nb(p)) for p in pts}, set(), []
    for p in sorted(pts, key=lambda p: deg[p] == 2):
        if deg[p] == 0:
            out.append([p, p])
        for q in nb(p):
            if (p, q) in seen:
                continue
            line = [p, q]
            seen |= {(p, q), (q, p)}
            while deg[line[-1]] == 2:
                n = [x for x in nb(line[-1]) if x != line[-2] and (line[-1], x) not in seen]
                if not n:
                    break
                seen |= {(line[-1], n[0]), (n[0], line[-1])}
                line.append(n[0])
            out.append(line)
    keep = [l for l in out if len(l) > 4 or min(deg[l[0]], deg[l[-1]]) > 1]
    return [np.array(l, np.float32) for l in keep or out]


class Face:
    """One typeface, or one person's hand, for a whole page: the same font and the same habits on every call."""

    def __init__(self, F, L, r, hand=False, bold=False):
        self.F, self.L, self.has, self.seed, self.whole = F, L, F.has, r.randrange(1 << 30), F.whole
        self.font, self.glyph, self.by_hand = F.font, F.glyph, hand
        self.hand = F.hand
        self.mode = r.choices(["letters", "handfont", "pen"], [5, 2, 3] if L else [0, 3, 5])[0]
        need = set("ሀለሐመሠረሰቀበተኅነአከወዐዘየደጀገጠጸፀፈፐ፡።፣")
        pool = (
            (F.hand if self.mode == "handfont" else F.whole)
            if hand
            else [p for p in F.eth if any(k in p for k in (HEAD if bold else TEXT))]
        )
        while not hand:  # print_line draws its setting from r: small type is neither fat nor pulled apart
            q = random.Random(self.seed)
            track = q.choice([0, 0, 0, 0, q.uniform(-2.5, 0), q.uniform(1, 9), q.uniform(8, 26)])
            q.uniform(0.8, 1.8)
            if track < 9 and q.choice([0, 0, 0, 0, 0, 1, 2]) <= bold:
                break
            self.seed = r.randrange(1 << 30)
        self.p = r.choice([p for p in pool if need <= F.has[p]] or pool)
        self.l = r.choice(
            [p for p in F.lat if ("Bold" in p) == bold and "Oblique" not in p and "Italic" not in p] or F.lat
        )

    def pick(self, text, r, pool=None):
        n = {c for c in text if c != " " and not c.isascii()}
        if n <= self.has[self.p]:
            return self.p, self.l
        return self.F.pick(text, r, pool)

    def strokes(self, p, c):
        k = ("joined", p, c)
        if k not in self.F.sk:
            m, x, y, a = self.glyph(p, c)
            self.F.sk[k] = (
                [s + (x, y) for s in trace(thin(cv2.copyMakeBorder((m > 0.5).astype(np.uint8), 1, 1, 1, 1, 0)))],
                a,
            )
        return self.F.sk[k]

    def draw(self, t, rng):
        r = random.Random(self.seed)
        return hand_line(self, self.L, t, r, rng, self.mode) if self.by_hand else print_line(self, t, r)


class Page:
    def __init__(self, G, w, h):
        self.G, self.r, self.rng, self.w, self.h = G, G.r, G.rng, w, h
        self.print, self.hand, self.art = (np.zeros((h, w), np.float32) for _ in range(3))
        self.lines, self.marks, self.row = [], [], 0
        r = self.r
        self.body, self.head = Face(G.F, G.L, r), Face(G.F, G.L, r, bold=True)
        self.pen, self.pen2 = (
            Face(G.F, G.L, r, hand=True),
            Face(G.F, G.L, r, hand=True),
        )  # who fills it in, who signs it off
        self.grey = r.uniform(130, 215)  # how dark the printed rules are
        self.fill = r.choice(["rule", "dots", "dashes"])

    # ---- words
    def say(self, t, x, y, size, face=None, align="l", maxw=None, **tag):
        """Write t with its left ink edge (or centre, or right edge) at x and its baseline at y; returns the right edge."""
        t = self.G.T.clean(t)
        face = face or self.body
        a = face.draw(t, self.rng) if t else None
        if a is None:
            return x
        s = size / EM
        xs = np.nonzero(a.max(0) > 0.35)[0]
        if len(xs) < 2:
            return x
        a, sx = a[:, max(0, xs[0] - 2) : xs[-1] + 3], s
        if maxw and a.shape[1] * s > maxw:  # no room: people and typists squeeze, then write smaller
            sx = max(s * 0.72, maxw / a.shape[1])
            s = min(s, maxw / a.shape[1] / 0.72)
            sx = min(sx, maxw / a.shape[1])
        a = cv2.resize(a, (max(2, round(a.shape[1] * sx)), max(2, round(a.shape[0] * s))), interpolation=cv2.INTER_AREA)
        x0 = int(x - (a.shape[1] / 2 if align == "c" else a.shape[1] if align == "r" else 0))
        y0 = int(y - 2 * EM * s)
        if face.by_hand:  # a hand drifts, but it sits on the line it was given
            v = np.cumsum(a.sum(1))
            y0 = int(y + self.r.gauss(0.02, 0.05) * size - np.searchsorted(v, v[-1] * 0.985))
        ya, yb, xa, xb = max(0, y0), min(self.h, y0 + a.shape[0]), max(0, x0), min(self.w, x0 + a.shape[1])
        if yb - ya < 3 or xb - xa < 3:
            return x
        q = a[ya - y0 : yb - y0, xa - x0 : xb - x0]
        L = self.hand if face.by_hand else self.print
        np.maximum(L[ya:yb, xa:xb], q, out=L[ya:yb, xa:xb])
        yy, xx = np.nonzero(q.max(1) > 0.3)[0], np.nonzero(q.max(0) > 0.3)[0]
        if len(yy) and len(xx):
            assert x0 >= 0 and x0 + a.shape[1] <= self.w + 2, f"off the page: {t}"
            self.lines.append(
                dict(
                    text=t,
                    box=[xa + int(xx[0]), ya + int(yy[0]), xa + int(xx[-1]) + 1, ya + int(yy[-1]) + 1],
                    by="hand" if face.by_hand else "print",
                    row=self.row,
                    **tag,
                )
            )
        return x0 + a.shape[1]

    def para(self, t, x, y, size, width, lead=1.55, face=None, indent=0):
        w = t.split()
        face = face or self.body
        i = 0
        while w:
            n = max(1, min(len(w), int(width / (size * 3.2)) + 3))
            room = width - (indent if i == 0 else 0)
            while n > 1:  # the most words that fit
                a = face.draw(self.G.T.clean(" ".join(w[:n])), self.rng)
                z = np.nonzero(a.max(0) > 0.35)[0] if a is not None else [0, 1]
                if (z[-1] - z[0]) * size / EM <= room:
                    break
                n -= 1
            self.row += 1
            self.say(" ".join(w[:n]), x + width - room, y, size, face, maxw=room)
            w = w[n:]
            y += int(size * lead)
            i += 1
        return y

    # ---- what is drawn but not read
    def rule(self, x0, x1, y, t=2, kind="rule", tone=None):
        v = tone or self.grey
        if kind == "rule":
            cv2.line(self.art, (int(x0), int(y)), (int(x1), int(y)), v, t)
        elif kind == "dots":
            for x in range(int(x0), int(x1), 9):
                cv2.circle(self.art, (x, int(y)), 1, v, -1)
        else:
            for x in range(int(x0), int(x1) - 7, 13):
                cv2.line(self.art, (x, int(y)), (x + 7, int(y)), v, t)

    def box(self, x0, y0, x1, y1, t=2, tone=None):
        cv2.rectangle(self.art, (int(x0), int(y0)), (int(x1), int(y1)), tone or self.grey, t)

    def shade(self, x0, y0, x1, y1, v):
        self.art[int(y0) : int(y1), int(x0) : int(x1)] = np.maximum(self.art[int(y0) : int(y1), int(x0) : int(x1)], v)

    def mark(self, k, *b):
        self.marks.append(dict(kind=k, box=[int(v) for v in b]))

    def photo(self, x, y, w, h):
        """A blurred stand-in for a portrait: nobody's face."""
        X, Y = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        g = 70 + 30 * Y
        g[((X / 0.75) ** 2 + ((Y - 1.05) / 0.75) ** 2) < 1] = 170
        g[((X / 0.42) ** 2 + ((Y + 0.15) / 0.5) ** 2) < 1] = 120
        self.art[y : y + h, x : x + w] = cv2.GaussianBlur(
            (g + noise(self.rng, h, w, 14) * 9).astype(np.float32), (0, 0), 2
        )
        self.box(x, y, x + w, y + h)
        self.mark("photo", x, y, x + w, y + h)

    def seal(self, x, y, s):
        """An invented emblem: rings and a random polygon."""
        for k, t in ((1, 3), (0.82, 1)):
            cv2.circle(self.art, (x, y), int(s * k), 150.0, t, cv2.LINE_AA)
        n = self.r.randint(5, 9)
        p = [
            (
                x + s * 0.7 * (1 if i % 2 else 0.45) * math.cos(i * math.pi / n),
                y + s * 0.7 * (1 if i % 2 else 0.45) * math.sin(i * math.pi / n),
            )
            for i in range(2 * n)
        ]
        cv2.fillPoly(self.art, [np.int32(p)], 120.0)
        self.mark("emblem", x - s, y - s, x + s, y + s)

    def sign(self, x, y, w, h):
        t = np.linspace(0, 1, 90)
        r = self.r
        k = [r.uniform(2, 9) for _ in range(3)]
        p = np.stack(
            [
                x + w * (0.8 * t + 0.1 * np.sin(t * k[0] * 6) + 0.05),
                y - h * (0.4 + 0.35 * np.sin(t * k[1] * 6 + 1) * (1 - t) + 0.15 * np.cos(t * k[2] * 7)),
            ],
            1,
        )
        cv2.polylines(self.art, [np.int32(p)], False, 170.0, 3, cv2.LINE_AA)
        self.mark("signature", p[:, 0].min() - 3, p[:, 1].min() - 3, p[:, 0].max() + 3, p[:, 1].max() + 3)

    def round_stamp(self, x, y, s, name):
        """An office stamp: rings, words round the edge, a date across. Violet on paper, mid grey to Indra."""
        n = 2 * s + 20
        m = np.zeros((n, n), np.float32)
        c = n // 2
        v = self.r.uniform(75, 140)
        for k in (1, 0.94, 0.56):
            cv2.circle(m, (c, c), int(s * k), 1.0, 2, cv2.LINE_AA)
        t = self.G.T.clean(name)
        for i, ch in enumerate(t):
            if ch == " ":
                continue
            g = self.G.F.glyph(self.body.p if ch in self.body.has[self.body.p] else self.body.l, ch)[0]
            k = s * 0.3 / EM
            a = 2 * math.pi * i / len(t) - math.pi / 2
            M = cv2.getRotationMatrix2D((g.shape[1] / 2, g.shape[0] / 2), -math.degrees(a) - 90, k)
            M[:, 2] += (c + 0.75 * s * math.cos(a) - g.shape[1] / 2, c + 0.75 * s * math.sin(a) - g.shape[0] / 2)
            np.maximum(m, cv2.warpAffine(g, M, (n, n)), out=m)
        m *= np.clip(0.75 + noise(self.rng, n, n, 12) * 0.3, 0.15, 1)
        a, b = max(0, y - c), max(0, x - c)
        q = self.art[a : y - c + n, b : x - c + n]
        w = m[a - y + c :, b - x + c :][: q.shape[0], : q.shape[1]] * v
        np.maximum(q, w, out=q)
        self.mark("stamp", x - s, y - s, x + s, y + s)

    # ---- pieces every form is made of
    def label(self, am, style):
        e = EN.get(am, "")
        return (
            {"slash": f"{am}/{e}/:-", "short": f"{am}/{e}", "am": f"{am}፡", "colon": f"{am}: "}.get(style, am)
            if e
            else am + self.r.choice([":", "፡", "፡-"])
        )

    def field(self, am, val, x, y, x1, size, style="slash", typed=False, face=None, pad=8):
        """Label, a line to write on, and the answer sitting on it, over it or a little under it."""
        self.row += 1
        e = self.say(self.label(am, style if style != "under" else "am"), x, y, size)
        if style == "under" and am in EN:
            self.say(EN[am], x, y + size * 1.02, size * 0.8)
        self.rule(e + 5, x1, y + 4, self.r.choice([1, 2]), self.fill)
        if val:
            f = face or (self.head if typed else self.pen)
            k = 1.0 if typed else self.r.uniform(1.15, 1.7)
            self.say(
                val,
                e + pad + self.r.uniform(0, 0.12) * max(0, x1 - e),
                y - (0 if typed else self.r.gauss(1, 4)),
                size * k,
                f,
                maxw=max(40, x1 - e - pad),
                answer=True,
            )
        return e

    def tick(self, t, x, y, size, on):
        e = self.say(t, x, y, size)
        s = int(size * 1.05)
        self.box(e + 12, y - s + 4, e + 12 + s, y + 4)
        if on:
            cv2.polylines(
                self.art,
                [np.int32([(e + 12, y - s * 0.5), (e + 12 + s * 0.4, y), (e + 18 + s, y - s * 1.1)])],
                False,
                200.0,
                3,
                cv2.LINE_AA,
            )
        self.mark("tick", e + 12, y - s * 1.1, e + 18 + s, y + 6)
        return e + 12 + s + 30

    def cells(self, t, x, y, s, face=None):
        """One character to a box, as account and tax numbers are asked for. One line of truth."""
        self.row += 1
        n0 = len(self.lines)
        for i, c in enumerate(t):
            self.box(x + i * s, y - s + 6, x + (i + 1) * s, y + 6)
            self.say(c, x + i * s + s * 0.5 + self.r.gauss(0, 1.5), y - 1, s * 0.82, face or self.pen, "c")
        q = self.lines[n0:]
        del self.lines[n0:]
        if q:
            b = np.array([l["box"] for l in q])
            self.lines.append(
                dict(
                    text=t,
                    box=[int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 2].max()), int(b[:, 3].max())],
                    by=q[0]["by"],
                    row=self.row,
                    cells=True,
                    answer=True,
                )
            )
        return x + len(t) * s

    def table(self, x, y, cols, rows, rh, size, head, face=None):
        """head: titles; rows: lists of cell texts. Cells take the page's pen, digits to the right."""
        X = np.cumsum([x] + cols)
        H = int(rh * (1.6 if any("|" in h for h in head) else 1.1))
        if self.r.random() < 0.5:
            self.shade(x, y, X[-1], y + H, 32)
        self.row += 1
        for i, h in enumerate(head):
            for j, p in enumerate(h.split("|")):
                self.say(
                    p,
                    (X[i] + X[i + 1]) / 2,
                    y + size * 1.15 * (j + 1),
                    size * (0.8 if j else 0.95),
                    self.head,
                    "c",
                    cols[i] - 8,
                )
        for k in range(len(rows) + 1):
            self.rule(x, X[-1], y + H + k * rh)
        self.rule(x, X[-1], y)
        [cv2.line(self.art, (int(v), y), (int(v), y + H + len(rows) * rh), self.grey, 2) for v in X]
        for k, row in enumerate(rows):
            self.row += 1
            for i, c in enumerate(row):
                f = face or (self.body if i == 0 else self.pen)
                num = c.replace(",", "").replace(".", "").isdigit()
                b = y + H + (k + 1) * rh - rh * 0.28 + (self.r.gauss(0, 2) if f.by_hand else 0)
                if c:
                    self.say(
                        c,
                        X[i + 1] - 8 if num and i else X[i] + 8,
                        b,
                        size * (self.r.uniform(1.05, 1.3) if f.by_hand else 1),
                        f,
                        "r" if num and i else "l",
                        cols[i] - 14,
                        cell=True,
                    )
        return y + H + len(rows) * rh

    def specimen(self):
        """Small, visible, and clear of every line of text."""
        s = max(15, self.w // 85)
        m = Face(self.G.F, None, random.Random(5)).draw("SPECIMEN - ናሙና", self.rng)
        xs, ys = np.nonzero(m.max(0) > 0.3)[0], np.nonzero(m.max(1) > 0.3)[0]
        m = m[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
        k = s / m.shape[0]
        m = cv2.resize(m, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        h, w = m.shape
        for x, y in [
            (self.w - w - 14, self.h - h - 8),
            (14, self.h - h - 8),
            (self.w - w - 14, 8),
            (14, 8),
            ((self.w - w) // 2, self.h - h - 8),
        ]:
            if all(
                l["box"][2] < x - 8 or l["box"][0] > x + w + 8 or l["box"][3] < y - 6 or l["box"][1] > y + h + 6
                for l in self.lines
            ):
                break
        else:
            raise AssertionError("no room for the SPECIMEN mark")
        self.art[y : y + h, x : x + w] = m * 150
        self.mark("specimen", x, y, x + w, y + h)


class Gen:
    def __init__(self, seed):
        c = vocab(META)
        self.T, self.F, self.L = Text(c, seed), Fonts(c), Letters()
        self.seed(seed)

    def seed(self, s):
        self.r, self.rng = random.Random(s), np.random.default_rng(s)
        self.T.r = random.Random(s)

    # ---- invented facts
    def name(self, n=3):
        return " ".join(self.r.choice(self.T.names) for _ in range(n))

    def latin(self, n=3):
        return " ".join(self.r.choice(self.T.latin).title() for _ in range(n))

    def dig(self, n):
        return "".join(self.r.choice("0123456789") for _ in range(n))

    def date(self, lo=2005, hi=2019):
        r = self.r
        d, m, y = r.randint(1, 30), r.randint(1, 12), r.randint(lo, hi)
        return r.choice(
            [f"{d:02}/{m:02}/{y}", f"{d}/{m}/{y} ዓ.ም", f"{d}-{m}-{y % 100:02}", f"{MONTHS[m]} {d} ቀን {y} ዓ.ም"]
        )

    def value(self, am):
        r = self.r
        return {
            "ጾታ": r.choice(["ወንድ", "ሴት"]),
            "ዜግነት": r.choice(["ኢትዮጵያዊ", "ኢትዮጵያዊት"]),
            "ስም": self.name(1),
            "የአባት ስም": self.name(1),
            "የአያት ስም": self.name(1),
            "ክልል": "ናሙና",
            "ዞን": r.choice(["ምዕራብ", "ደቡብ", "ሰሜን"]),
            "ክፍለ ከተማ": r.choice(["አራዳ", "ቦሌ", "ምሳሌ"]),
            "ወረዳ": f"{r.randint(1, 15):02}",
            "ቀበሌ": f"{r.randint(1, 24):02}",
            "የቤት ቁጥር": r.choice([self.dig(3), f"{self.dig(4)}/ሀ", "አዲስ"]),
            "ስልክ ቁጥር": "09" + self.dig(8),
            "ሥራ": r.choice(["መምህር", "ነጋዴ", "ሹፌር", "የግል ሥራ", "ተማሪ"]),
            "ኢ-ሜይል": f"{r.choice(self.T.latin).lower()}{self.dig(2)}@example.et",
            "የትውልድ ቦታ": r.choice(self.T.places),
            "ደረጃ": r.choice(["ሕዝብ 1", "ደረቅ 2", "አውቶሞቢል"]),
            "የደም ዓይነት": r.choice(["O+", "A+", "B-"]),
            "ካፒታል": f"ብር {r.randint(5, 900) * 1000:,}.00",
            "የንግድ ዘርፍ": r.choice(["የመለዋወጫ ችርቻሮ ንግድ", "የሆቴል አገልግሎት", "የእህል ጅምላ ንግድ"]),
            "ምክንያት": r.choice(["ለጥገና", "ለመድን ክፍያ", "ተቀማጭ"]),
        }.get(am) or (self.date() if "ቀን" in am else self.dig(10) if "ቁጥር" in am else self.name())

    def head(self, p, y, size, name=None, title="", seals=2):
        a, e = (name or self.r.choice(OFFICE)).split("|")
        c = p.w // 2
        if seals:
            p.seal(int(size * 2.9), int(y + size * 1.5), int(size * 1.9))
        if seals > 1:
            p.seal(int(p.w - size * 2.9), int(y + size * 1.5), int(size * 1.9))
        for t, k in ((a, 1.25), (e, 1.0), (title.split("|")[0], 1.3), ((title.split("|") + [""])[1], 1.0)):
            if t:
                y += int(size * k * 1.35)
                p.row += 1
                p.say(t, c, y, size * k, p.head, "c", p.w - size * 11)
        return y + int(size * 0.6), a

    # ---- the papers
    def form(self, v):
        """Numbered questions in two languages, tick boxes, a photo box, a declaration, 'for office use'."""
        p, r = Page(self, 1654, 2339), self.r
        s = r.choice([27, 30, 33])
        st = r.choice(["slash", "under", "am"])
        lead = int(s * (2.7 if st == "under" else 2.15))
        y, off = self.head(
            p,
            70,
            s,
            title=r.choice(["የነዋሪነት ማመልከቻ ቅጽ|Residence Application Form", "የሥራ ፈቃድ እድሳት ቅጽ|Work Permit Renewal Form"]),
        )
        p.photo(1330, y + 10, 230, 290) if r.random() < 0.5 else p.box(1330, y + 10, 1560, y + 300)
        y += lead
        p.field("ቀን", self.date(2017, 2019), 900, y, 1290, s, "am")
        y += lead
        q = [
            ["ሙሉ ስም"],
            ["የእናት ስም"],
            ["ጾታ", "ዜግነት"],
            ["የትውልድ ቀን", "የትውልድ ቦታ"],
            ["ክልል", "ዞን", "ክፍለ ከተማ"],
            ["ወረዳ", "ቀበሌ", "የቤት ቁጥር"],
            ["ስልክ ቁጥር", "ኢ-ሜይል"],
            ["ሥራ", "የመታወቂያ ቁጥር"],
        ]
        for i, f in enumerate(q):
            p.row += 1
            p.say(f"{i + 1}.", 95, y, s)
            x, R = 150, 1290 if y < 760 else 1560
            w = (R - x) / len(f)
            for k in f:
                p.field(
                    k,
                    self.value(k) if r.random() < 0.92 else "",
                    x,
                    y,
                    x + w - 22,
                    s,
                    st if len(f) < 3 or st == "under" else "am",
                )
                x += w
            y += lead
        p.row += 1
        p.say("9.", 95, y, s)
        x = p.say("የጋብቻ ሁኔታ፡", 150, y, s) + 40
        on = r.randrange(3)
        for i, t in enumerate(["ያገባ/Married", "ያላገባ/Single", "የተፋታ/Divorced"]):
            x = p.tick(t, x, y, s, i == on) + 20
        y += lead
        p.row += 1
        p.say("10. የግብር ከፋይ መለያ ቁጥር", 95, y, s)
        p.cells(self.dig(10), 800, y, int(s * 1.45))
        y += int(lead * 1.3)
        y = p.table(
            100,
            y,
            [90, 620, 330, 410],
            [
                [str(i + 1), self.name(), self.value("ስልክ ቁጥር"), self.date()] if i < 3 else [str(i + 1), "", "", ""]
                for i in range(4)
            ],
            int(s * 1.9),
            s,
            ["ተ.ቁ|No.", "ሙሉ ስም|Full Name", "ስልክ|Tel.", "ቀን|Date"],
        ) + int(s * 2)
        y = p.para(r.choice(CLAUSE[:1] + CLAUSE[4:]) + " " + CLAUSE[5], 100, y, s, 1450) + int(s)
        p.field("ስም", self.name(), 100, y, 780, s, "am")
        e = p.field("ፊርማ", "", 830, y, 1200, s, "am")
        p.sign(e + 20, y, 200, 60)
        p.field("ቀን", self.date(2017, 2019), 1240, y, 1560, s, "am")
        y += int(s * 1.6)
        p.rule(100, 1555, y, 3)
        y += int(s * 1.7)
        p.row += 1
        p.say("ለቢሮ አገልግሎት ብቻ/For office use only", 827, y, s, p.head, "c")
        y += lead
        p.field("ያረጋገጠው ሠራተኛ ስም", self.name(), 100, y, 1100, s, "am", face=p.pen2)
        p.round_stamp(1330, y + 30, 125, off + " * " + off + " * ")
        p.sign(1150, y + 20, 200, 80)
        y += lead
        p.field("ቀን", self.date(2017, 2019), 100, y, 700, s, "am", face=p.pen2)
        return p

    def driving(self, v):
        """A plastic card: small type on fine waves, a photo, a stamp; older ones are filled in by hand."""
        p, r = Page(self, 1040, 660), self.r
        typed = v % 3 != 1
        s = r.choice([20, 22])
        p.waves = True
        y, off = self.head(p, 14, s, OFFICE[2], "የአሽከርካሪ ብቃት ማረጋገጫ ፈቃድ|Driver's Qualification Certification Licence", 1)
        p.shade(0, 0, p.w, y, 14)
        p.photo(34, y + 26, 200, 250)
        y += 48
        p.fill = "dots" if not typed else p.fill
        for f in [
            ["ሙሉ ስም"],
            ["የፈቃድ ቁጥር"],
            ["ጾታ", "ዜግነት"],
            ["የትውልድ ቀን", "የደም ዓይነት"],
            ["ክፍለ ከተማ", "ወረዳ"],
            ["ደረጃ"],
            ["የተሰጠበት ቀን"],
            ["የሚያበቃበት ቀን"],
        ]:
            x, w = 262, 750 / len(f)
            for k in f:
                self.card(p, k, x, y, x + w - 14, s, typed)
                x += w
            y += int(s * 1.95)
        p.round_stamp(214, 470, 74, off + " * ")
        p.sign(60, 600, 150, 50)
        p.row += 1
        p.say("ፊርማ/Signature", 40, 628, s * 0.85)
        return p

    def card(self, p, k, x, y, x1, s, typed):
        if typed:
            p.row += 1
            e = p.say(p.label(k, "short"), x, y, s * 0.86)
            p.say(
                self.value(k) if k != "ሙሉ ስም" else self.name(),
                e + 12,
                y,
                s * 1.08,
                p.head,
                maxw=max(30, x1 - e - 12),
                answer=True,
            )
        else:
            p.field(k, self.value(k), x, y, x1, s, "short")

    def idcard(self, v):
        """A resident's card: card paper, dotted lines, blue pen, a photo under a stamp."""
        p, r = Page(self, 1040, 700), self.r
        s = r.choice([20, 22, 24])
        p.waves = r.random() < 0.4
        p.fill = r.choice(["dots", "rule"])
        typed = v % 3 == 2
        p.box(8, 8, 1031, 670, 3)
        y, off = self.head(p, 16, s, OFFICE[3], "የነዋሪነት መታወቂያ ካርድ|Resident's Identity Card", 1)
        p.photo(800, y + 14, 200, 240)
        y += 46
        for f in [
            ["ሙሉ ስም"],
            ["የእናት ስም"],
            ["ጾታ", "የትውልድ ቀን"],
            ["ክፍለ ከተማ", "ወረዳ"],
            ["የቤት ቁጥር", "ሥራ"],
            ["ስልክ ቁጥር"],
            ["የአደጋ ጊዜ ተጠሪ"],
            ["የተሰጠበት ቀን", "የመታወቂያ ቁጥር"],
        ]:
            R = 780 if y < 440 else 1010
            x, w = 34, (R - 34) / len(f)
            for k in f:
                self.card(p, k, x, y, x + w - 12, s, typed)
                x += w
            y += int(s * 2.0)
        p.round_stamp(790, 395, 84, off + " * ")
        p.say("ፊርማ", 760, 610, s)
        p.rule(830, 1000, 614, 1, "dots")
        p.sign(840, 612, 140, 50)
        return p

    def trade(self, v):
        """A certificate: a patterned border, big titles, bilingual labels, typed answers, numbered small print."""
        p, r = Page(self, 1654, 2339), self.r
        s = r.choice([30, 34])
        p.waves = r.random() < 0.6
        for k in (28, 40, 64):
            p.box(k, k, p.w - k, p.h - k, 3)
        for x in range(46, p.w - 50, 18):
            for yy in (52, p.h - 52):
                cv2.circle(p.art, (x, yy), 6, 110.0, 1)
        for yy in range(52, p.h - 50, 18):
            for x in (52, p.w - 52):
                cv2.circle(p.art, (x, yy), 6, 110.0, 1)
        y, off = self.head(p, 110, int(s * 1.25), OFFICE[1], "የንግድ ሥራ ፈቃድ|Business Licence")
        y += 30
        p.photo(1330, y, 210, 260)
        y += int(s * 2)
        typed = v % 3 != 2
        for i, k in enumerate(
            ["የፈቃድ ቁጥር", "የምዝገባ ቁጥር", "የግብር ከፋይ መለያ ቁጥር", "የንግድ ስም", "የባለቤቱ ስም", "ዜግነት", "የንግድ ዘርፍ", "ካፒታል", "አድራሻ"]
        ):
            val = (
                f"ናሙና ክልል፣ {self.r.choice(['ሰሜን', 'ደቡብ'])} ዞን፣ ወረዳ {self.r.randint(1, 15):02}፣ የቤት ቁጥር {self.dig(3)}"
                if k == "አድራሻ"
                else self.name(2) + " ንግድ"
                if k == "የንግድ ስም"
                else self.value(k)
            )
            p.row += 1
            p.say(f"{i + 1}.", 105, y, s)
            e = p.say(k + "፡", 160, y, s)
            p.say(EN[k], 160, y + s * 1.1, s * 0.85)
            R = 1300 if y < 900 else 1540
            p.rule(e + 10, R, y + 5, 1, p.fill)
            p.say(val, max(e + 20, 560), y, s * 1.1, p.head if typed else p.pen, maxw=R - max(e + 20, 560), answer=True)
            y += int(s * 2.9)
        y = (
            p.para(
                "ይህ የንግድ ሥራ ፈቃድ በንግድ ምዝገባና ፈቃድ ደንብ መሠረት ዛሬ "
                + f"{self.r.choice(MONTHS)} {geez(r.randint(1, 30))} ቀን {geez(r.randint(2012, 2018))} ዓ.ም"
                + " ተሰጠ። "
                + CLAUSE[1],
                110,
                y + 10,
                s,
                1430,
            )
            + 10
        )
        y = p.para(
            "This Business Licence is issued in accordance with the regulation on commercial registration and licensing.",
            110,
            y,
            s * 0.9,
            1430,
        ) + int(s * 1.5)
        e = p.field("የኃላፊው ስም", self.name(), 110, y, 900, s, "am", typed)
        y += int(s * 2.6)
        p.field("ፊርማ", "", 110, y, 700, s, "am")
        p.sign(260, y, 260, 90)
        p.round_stamp(1100, y - 20, 150, off + " * " + off + " * ")
        y += int(s * 3)
        p.row += 1
        p.say("ማሳሰቢያ/Notice", 110, y, s * 0.9, p.head)
        y += int(s * 1.6)
        for i, t in enumerate(self.r.sample(CLAUSE, 3)):
            y = p.para(f"{i + 1}. {t}", 130, y, s * 0.75, 1400)
        return p

    def receipt(self, v):
        """v even: a receipt-book voucher filled by hand. v odd: a till slip on narrow thermal paper."""
        r = self.r
        no = self.dig(7)
        tot = r.randint(90, 95000)
        if v % 2:
            p = Page(self, 600, 1500)
            s = r.choice([25, 28])
            p.dots = r.random() < 0.6
            y = 60
            off = OFFICE[4].split("|")
            mono = p.body
            mono.l = next(q for q in self.F.lat if "Mono" in q)
            p.head = mono
            for t in [off[1].upper(), off[0], f"TIN: {self.dig(10)}", "አድራሻ፡ ምሳሌ ከተማ", f"TEL. 09{self.dig(8)}"]:
                p.row += 1
                p.say(t, 300, y, s, mono, "c", 560)
                y += int(s * 1.35)
            y += 16
            p.row += 1
            p.say(f"FS No. {self.dig(8)}", 24, y, s, mono)
            y += int(s * 1.35)
            p.row += 1
            p.say(self.date(2018, 2019).split(" ")[0], 24, y, s, mono)
            p.say(f"{r.randint(8, 19):02}:{r.randint(0, 59):02}", 576, y, s, mono, "r")
            y += int(s * 1.5)
            p.row += 1
            p.say("የገንዘብ ደረሰኝ / CASH SALES", 300, y, s, mono, "c", 560)
            y += 14
            p.rule(24, 576, y, 2, "dashes")
            y += int(s * 1.5)
            sub = 0
            for g in r.sample(GOODS, r.randint(4, 8)):
                n, u = r.randint(1, 9), r.randint(20, 4000)
                sub += n * u
                p.row += 1
                p.say(g, 24, y, s, mono)
                y += int(s * 1.3)
                p.row += 1
                p.say(f"{n} x {u:,}.00", 50, y, s, mono)
                p.say(f"*{n * u:,}.00", 576, y, s, mono, "r")
                y += int(s * 1.4)
            p.rule(24, 576, y - 10, 2, "dashes")
            y += int(s * 1.1)
            for a, b in [("TXBL1", sub), ("TAX1 15.00%", sub * 0.15), ("ጠቅላላ/TOTAL", sub * 1.15), ("CASH", sub * 1.15)]:
                p.row += 1
                k = 1.25 if "TOTAL" in a else 1
                p.say(a, 24, y, s * k, mono)
                p.say(f"*{b:,.2f}", 576, y, s * k, mono, "r")
                y += int(s * 1.5)
            p.row += 1
            p.say("እናመሰግናለን!", 300, y + 10, s, mono, "c")
            y += int(s * 1.9)
            p.row += 1
            p.say(f"ET NMN{self.dig(7)}", 300, y, s, mono, "c")
            p.h = y + 90
            p.print, p.hand, p.art = p.print[: p.h], p.hand[: p.h], p.art[: p.h]
            return p
        p = Page(self, 1500, 1010)
        s = r.choice([27, 30])
        y, off = self.head(p, 24, s, title="የገንዘብ መቀበያ ደረሰኝ|Cash Receipt Voucher")
        p.row += 1
        p.say(f"ቁጥር/No. {no}", 1450, y + 6, s * 1.2, p.head, "r")
        y += int(s * 2.2)
        p.field("ቀን", self.date(2017, 2019), 1000, y, 1450, s)
        L = int(s * 2.2)
        y += L
        p.field("የከፋይ ስም", self.name(), 60, y, 1450, s, "am")
        y += L
        p.field("በፊደል", words(tot) + " ብር ብቻ", 60, y, 1450, s)
        y += L
        p.field("ምክንያት", r.choice(["ለመኪና ጥገና የተከፈለ", "የቤት ኪራይ ለሁለት ወር", "የዕቃ ሽያጭ ዋጋ"]), 60, y, 1450, s)
        y += int(L * 0.9)
        x = 60
        on = r.random() < 0.6
        p.row += 1
        x = p.tick("በጥሬ ገንዘብ/Cash", x, y, s, on) + 20
        x = p.tick("በቼክ/Cheque", x, y, s, not on) + 20
        p.field("ቼክ ቁጥር", "" if on else self.dig(8), x, y, 1450, s, "am")
        y += int(s * 1.2)
        p.box(60, y, 520, y + int(s * 2.5), 3)
        p.row += 1
        e = p.say("ብር/Birr", 76, y + int(s * 1.65), s * 1.1, p.head)
        p.say(f"{tot:,}.00", e + 24, y + int(s * 1.7), s * 1.6, p.pen, maxw=500 - e - 24, answer=True)
        y += int(s * 1.9)
        p.field("የተቀባይ ስም", self.name(2), 640, y, 1450, s, "am", face=p.pen2)
        y += int(s * 2.4)
        p.field("ፊርማ", "", 640, y, 1100, s)
        p.sign(880, y, 180, 70)
        p.round_stamp(1270, y - 30, 105, off + " * " + off + " * ")
        p.row += 1
        p.say(CLAUSE[3], 60, p.h - 50, s * 0.8)
        return p

    def letter(self, v):
        """v 0: a typed office letter. v 1: an application written by hand on ruled paper. v 2: by hand on plain paper."""
        p, r = Page(self, 1654, 2339), self.r
        k = v % 3
        T = self.T
        s = r.choice([32, 36]) if not k else r.choice([44, 50, 56])
        f = p.body if not k else p.pen
        lead = 1.7 if not k else r.uniform(1.4, 1.75)
        body = " ".join(
            ["ከላይ በርዕሱ እንደተጠቀሰው"]
            + [T.prose(6, 14) + r.choice(["።", "፡፡", "፣", "፤"]) for _ in range(7 if k else 11)]
            + ["ስለሆነም ተገቢው ትብብር እንዲደረግልኝ በአክብሮት እጠይቃለሁ።"]
        )
        if not k:
            y, off = self.head(p, 70, 34, OFFICE[0])
            p.rule(90, 1564, y + 12, 3)
            y += 80
        else:
            y, off = 190, OFFICE[0].split("|")[0]
        q = f if k else None
        p.row += 1
        if not k:
            p.field("ቁጥር", f"ምከ/{self.dig(3)}/{self.dig(2)}", 1080, y, 1560, s, "am")
            y += int(s * 1.8)
            p.field("ቀን", self.date(2017, 2019), 1080, y, 1560, s, "am")
            y += int(s * 2)
        else:
            p.say("ቀን " + self.date(2017, 2019), 1540, y, s, q, "r")
            y += int(s * lead)
        base = y - int(s * lead) if k else 0
        for t in ["ለ" + r.choice(OFFICE).split("|")[0], r.choice(["ምሳሌ ከተማ", "ናሙና"])]:
            p.row += 1
            p.say(t, 120, y, s, q, maxw=1300)
            y += int(s * lead)
        p.row += 1
        p.say(
            "ጉዳዩ፡- " + r.choice(["ስለ ዕረፍት ፈቃድ ጥያቄ", "የካሳ ክፍያ ስለመጠየቅ", "የሥራ ልምድ ማስረጃ ይመለከታል"]),
            827,
            y + int(s * lead) * (k == 0),
            s,
            q or p.head,
            "c",
            1400,
        )
        y += int(s * lead) * (2 + (k == 0))
        for t in (body[: len(body) // 2].rsplit(" ", 1)[0], body[len(body) // 2 :].split(" ", 1)[1]):
            y = p.para(t, 120, y, s, 1420, lead, f, 90)
        y += int(s * lead) * (k != 1)
        p.row += 1
        p.say("ከሰላምታ ጋር", 1300, y, s, q, "c")
        y += int(s * lead)
        p.row += 1
        p.say(self.name(), 1300, y, s, p.pen, "c", 560)
        y += int(s * lead)
        p.sign(1160, y, 260, 90)
        if not k:
            p.round_stamp(980, y - 40, 130, off + " * " + off + " * ")
            y += int(s * 2)
            p.row += 1
            p.say("ግልባጭ፡-", 120, y, s * 0.85)
            y += int(s * 1.5)
            p.row += 1
            p.say("ለሰው ሀብት አስተዳደር", 170, y, s * 0.85)
        if k == 1:
            g = int(s * lead)
            for i in range(-1, (p.h - base) // g):
                p.rule(0, p.w, base + i * g + 6, 1, "rule", 70.0)
            cv2.line(p.art, (95, 0), (95, p.h), 80.0, 2)
        return p

    def table(self, v):
        """A goods list or repair estimate: bilingual heads, handwritten cells, a total."""
        p, r = Page(self, 1654, 2339), self.r
        s = r.choice([28, 32])
        y, off = self.head(
            p, 70, s, OFFICE[4], r.choice(["የጥገና ዋጋ ግምት|Repair Estimate", "የዕቃ መጠየቂያ ቅጽ|Store Requisition"])
        )
        y += int(s * 1.8)
        p.field("የደንበኛው ስም", self.name(), 100, y, 980, s, "am")
        p.field("ቀን", self.date(2017, 2019), 1020, y, 1555, s, "am")
        y += int(s * 2.2)
        p.field("የተሽከርካሪው ዓይነት", r.choice(CARS), 100, y, 980, s, "am")
        p.field("የሰሌዳ ቁጥር", f"ናሙ 3-{self.dig(5)}", 1020, y, 1555, s, "am")
        y += int(s * 1.5)
        rows, tot = [], 0
        for i in range(r.randint(9, 16)):
            n, u = r.randint(1, 12), r.randint(3, 900) * 10
            tot += n * u
            rows.append([str(i + 1), r.choice(GOODS), r.choice(UNITS), str(n), f"{u:,}.00", f"{n * u:,}.00"])
        rows += [[str(len(rows) + i + 1)] + [""] * 5 for i in range(r.randint(0, 3))]
        y = p.table(
            100,
            y,
            [90, 520, 180, 150, 240, 275],
            rows,
            int(s * r.choice([1.7, 2])),
            s,
            ["ተ.ቁ|No.", "የዕቃው ዝርዝር|Description", "መለኪያ|Unit", "ብዛት|Qty", "የአንዱ ዋጋ|Unit Price", "ጠቅላላ ዋጋ|Total"],
            p.body if v % 3 == 2 else None,
        ) + int(s * 1.9)
        for a, b in [("ድምር/Sub Total", tot), ("ተ.እ.ታ/VAT 15%", tot * 0.15), ("ጠቅላላ ድምር/Grand Total", tot * 1.15)]:
            p.row += 1
            p.say(a, 1250, y, s, p.head, "r")
            p.say(f"{b:,.2f}", 1545, y, s * 1.15, p.head if v % 3 == 2 else p.pen, "r", 280, answer=True)
            p.rule(1270, 1555, y + 7)
            y += int(s * 1.8)
        p.field("በፊደል", words(int(tot * 1.15)) + " ብር", 100, y, 1555, s)
        y += int(s * 2.4)
        p.field("ያዘጋጀው", self.name(2), 100, y, 700, s, "am")
        p.field("ያጸደቀው", self.name(2), 760, y, 1300, s, "am", face=p.pen2)
        p.round_stamp(1390, y + 20, 115, off + " * ")
        y += int(s * 2.2)
        p.field("ፊርማ", "", 100, y, 600, s, "am")
        p.sign(240, y, 200, 70)
        return p

    def bank(self, v):
        """A deposit slip: a box per digit, notes and coins counted in a small table, the sum in words."""
        p, r = Page(self, 1654, 1000), self.r
        s = r.choice([24, 27, 30])
        nm = r.choice(BANK)
        y, off = self.head(p, 18, int(s * 1.1), nm, "የገንዘብ ገቢ ማድረጊያ ቅጽ|Cash Deposit Slip", 1)
        tot = 0
        rows = []
        for d in (200, 100, 50, 10, 5, 1):
            n = r.choice([0, r.randint(1, 60)])
            tot += d * n
            rows.append([f"{d}", str(n) if n else "-", f"{d * n:,}" if n else "-"])
        tot = tot or 700
        p.table(
            1130,
            y + 6,
            [130, 140, 210],
            rows + [["ድምር", "", f"{tot:,}"]],
            int(s * 1.65),
            s,
            ["ብር|Notes", "ብዛት|Qty", "ድምር|Amount"],
        )
        y += int(s * 1.7)
        L = int(s * 2.3)
        p.field("ቀን", self.date(2017, 2019), 60, y, 560, s)
        p.field("ቅርንጫፍ", r.choice(self.T.places), 600, y, 1100, s, "short")
        y += int(L * 1.05)
        p.row += 1
        p.say("የሒሳብ ቁጥር/Account No.", 60, y, s)
        y += int(s * 1.75)
        p.cells("1000" + self.dig(9), 60, y, int(s * r.choice([1.6, 1.9])))
        y += int(L * 0.95)
        for k, t in [("የባለቤቱ ስም", self.name()), ("የአስገቢው ስም", self.name()), ("ስልክ ቁጥር", self.value("ስልክ ቁጥር"))]:
            p.field(k, t, 60, y, 1100, s)
            y += L
        p.field("በፊደል", words(tot) + " ብር ብቻ", 60, y, 1594, s)
        y += L
        p.field("የአስገቢው ፊርማ", "", 60, y, 640, s, "am")
        p.sign(330, y, 200, 60)
        p.field("የገንዘብ ተቀባይ ፊርማ", "", 700, y, 1250, s, "am")
        p.sign(1010, y, 180, 60)
        p.round_stamp(1430, y - 60, 100, off + " * ")
        p.box(20, 8, 1634, 975, 2)
        return p


KINDS = "form driving idcard trade receipt letter table bank".split()


def finish(p, how, G):
    """clean, scan or photo -> (grey page, truth). Boxes follow the page through every bend."""
    r, rng = G.r, G.rng
    H, W = p.h, p.w
    hs = np.median([l["box"][3] - l["box"][1] for l in p.lines])
    if how == "clean":
        g = 255 - p.art
        tp, th = 15, 55
        g = g * (1 - p.print) + np.minimum(g, tp) * p.print
        g = g * (1 - p.hand) + np.minimum(g, th) * p.hand
        return np.clip(g, 0, 255).astype(np.uint8), np.eye(3), 1.0
    base = r.choice([252, 246, 238, 225, 205, 185])
    g = paper(H, W, r, rng, base)
    if getattr(p, "waves", False):
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        for f, a, t in ((0.021, 12, 11), (0.034, -9, 13)):
            g -= ((np.abs((Y + a * np.sin(X * f)) % t - t / 2) < 0.8) * r.uniform(12, 34)).astype(np.float32)
    g -= p.art * (base - 40) / 215
    a = p.print
    if getattr(p, "dots", False):
        d = dot_matrix(a, random.Random(1))
        a = np.zeros_like(a)
        d = d[:H, :W]
        a[: d.shape[0], : d.shape[1]] = d
    for a, tone, hand in (
        (ink(a, r, rng, False), r.choice([5, 15, 40, 65]), False),
        (ink(p.hand, r, rng, True), r.choice([20, 45, 70, 95]), True),
    ):
        tone = max(0, min(tone, base - 95))
        g = g * (1 - a) + np.minimum(g, tone) * a
    M = np.eye(3)
    c = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    if how == "photo":  # held over a desk: a margin of table, a tilt, a keystone
        m = r.uniform(0.03, 0.09) * W
        D = int(2 * m)
        q = c * 1.0 + m + rng.normal(0, m * 0.28, (4, 2)).astype(np.float32)
        R = cv2.getRotationMatrix2D((W / 2 + m, H / 2 + m), r.gauss(0, 1.6), 1)
        q = (np.c_[q, np.ones(4)] @ R.T).astype(np.float32)
        M = cv2.getPerspectiveTransform(c, q)
        desk = np.full((H + D, W + D), r.choice([60, 95, 140, 200]), np.float32) + noise(rng, H + D, W + D, 60) * 12
        w = cv2.warpPerspective(np.ones((H, W), np.float32), M, (W + D, H + D))
        g = desk * (1 - w) + cv2.warpPerspective(g, M, (W + D, H + D))
        g = np.clip(g, 0, 255)
    else:
        R = cv2.getRotationMatrix2D((W / 2, H / 2), r.gauss(0, 0.5), 1)
        M = np.vstack([R, [0, 0, 1]])
        g = cv2.warpAffine(g, R, (W, H), borderMode=cv2.BORDER_REPLICATE)
    if how == "photo" and r.random() < 0.5:
        g = cv2.GaussianBlur(g, (0, 0), r.uniform(0.6, 1.3))
    while True:  # a scanner may answer in black and white; a phone never does
        q, s = sensor(g, r, rng, hs, base - 60)
        if how != "photo" or np.mean((q > q.min() + 25) & (q < q.max() - 25)) > 0.1:
            break
    g = q
    return g, np.diag([s, s, 1]) @ M, s


def legible(g, p, M, lines):
    """How well each line still shows its own words (gen.py's measure). A page a person could not read tests nobody."""
    c = cv2.warpPerspective(np.maximum(p.print, p.hand), M, g.shape[::-1])
    for l in lines:
        x0, y0, x1, y1 = l["box"]
        b = [x0, y0, max(x1, x0 + 3), max(y1, y0 + 5)]
        l["seen"] = round(seen(crop_line(g, b, max_width=1600), c, b, 1), 2)
    return np.mean([l["seen"] > 0.5 for l in lines]) > 0.85


def moved(box, M):
    x0, y0, x1, y1 = box
    q = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]
    return [round(float(v), 1) for v in (*q.min(0), *q.max(0))], [[round(float(v), 1) for v in a] for a in q]


def make(d, per, seed, only=KINDS):
    os.makedirs(d + "/clean", exist_ok=True)
    G = Gen(seed)
    for i, k in enumerate(KINDS):
        if k not in only:
            continue
        for v in range(per):
            G.seed(seed * 1000 + i * 100 + v)
            p = getattr(G, k)(v)
            p.specimen()
            for how in ("clean", ("scan", "photo")[(i + v) % 2]):
                for t in range(12):
                    g, M, s = finish(p, how, G)
                    L = [{**l, "box": b, "quad": q} for l in p.lines for b, q in [moved(l["box"], M)]]
                    if legible(g, p, M, L) or how == "clean":
                        break
                f = f"{d}/{'clean/' if how == 'clean' else ''}{k}-{v}"
                json.dump(
                    dict(
                        kind=k,
                        how=how,
                        size=[g.shape[1], g.shape[0]],
                        scale=round(float(s), 3),
                        lines=L,
                        marks=[{**m, "box": moved(m["box"], M)[0]} for m in p.marks],
                    ),
                    open(f + ".json", "w"),
                    ensure_ascii=False,
                    indent=0,
                )
                cv2.imwrite(f + ".png", g)
            print(
                k,
                v,
                how,
                g.shape,
                len(p.lines),
                "lines, legible",
                round(float(np.mean([l["seen"] > 0.5 for l in L])), 2),
                "after",
                t + 1,
                flush=True,
            )


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(
            sys.argv[2],
            int(sys.argv[3]) if len(sys.argv) > 3 else 3,
            int(sys.argv[4]) if len(sys.argv) > 4 else 1,
            sys.argv[5].split(",") if len(sys.argv) > 5 else KINDS,
        )
    else:
        ims = []
        for n in sys.argv[4:]:
            g = cv2.cvtColor(cv2.imread(f"{sys.argv[2]}/{n}.png", 0), cv2.COLOR_GRAY2BGR)
            t = json.load(open(f"{sys.argv[2]}/{n}.json"))
            for l in t["lines"]:
                cv2.polylines(g, [np.int32(l["quad"])], True, (0, 140, 0) if l["by"] == "print" else (220, 60, 0), 1)
            for m in t["marks"]:
                b = [int(x) for x in m["box"]]
                cv2.rectangle(g, b[:2], b[2:], (0, 0, 220), 1)
            k = 1100 / g.shape[0]
            ims.append(cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        cv2.imwrite(sys.argv[3], np.concatenate(ims, 1))
