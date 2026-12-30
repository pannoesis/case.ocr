"""Lines in every language but Ethiopic ones, for the gate and for the nothing-was-forgotten test.

Text: the system's own translations (about 185 languages). Fonts: whatever this PC draws them with.

  python -m training.recogniser.others make OUT.npz N WORKERS SEED      half Ethiopic, half other, labelled by language
"""

import glob, gettext, os, random, re, sys, unicodedata

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from training.recogniser import gen
from training.recogniser.draw import EM, hand_line

HELD = {
    "mr",
    "ne",
    "as",
    "fr",
    "pl",
    "uk",
    "ps",
    "ckb",
    "ug",
    "ja",
    "gu",
    "si",
    "my",
    "om",
    "so",
    "tr",
}  # never trained on
TAG = re.compile(r"<[^>]*>|%\S{0,3}|&\w+;|\{[^}]*\}|\\\w|_")
eth = lambda s: sum(0x1200 <= ord(c) <= 0x139F for c in s)


def script(c):
    try:
        return unicodedata.name(c).split()[0]
    except ValueError:
        return ""


def texts():
    d = {}
    for f in glob.glob("/usr/share/locale*/*/LC_MESSAGES/*.mo"):
        if 3000 < os.path.getsize(f) < 900000:
            d.setdefault(f.split("/")[-3].split("_")[0].split("@")[0], []).append(f)
    r, out = random.Random(1), {}
    for l, fs in d.items():
        v = set()
        for f in r.sample(sorted(fs), min(7, len(fs))):
            try:
                t = gettext.GNUTranslations(open(f, "rb"))._catalog.values()
            except Exception:
                continue
            v |= {" ".join(TAG.sub(" ", x).split()) for x in t if isinstance(x, str) and "\n" not in x and len(x) < 160}
        v = sorted(x for x in v if 3 <= len(x) <= 110)
        if len(v) > 40:
            out[l] = r.sample(v, min(1500, len(v)))
    return out


class Others(gen.Gen):
    def __init__(self, seed, held=False):
        super().__init__(seed)
        self.free, self.tx = True, texts()
        self.am = [
            x for l in ("am", "ti", "gez", "byn", "tig", "wal") for x in self.tx.pop(l, []) if eth(x) > len(x) / 2
        ]
        self.langs = sorted(l for l in self.tx if (l in HELD) == held)
        fs = [
            f
            for f in glob.glob("/usr/share/fonts/**/*.[ot]t[fc]", recursive=True)
            if not re.search("Ethiopic|Emoji|Symbol|Math|Dingbat|Bitmap|Adobe", f)
        ]
        self.by = {}
        for f in fs:
            m = re.search(r"Noto(?:Sans|Serif|Naskh|Nastaliq|Kufi)([A-Z][a-zA-Z]*?)(?:UI)?-", os.path.basename(f))
            self.by.setdefault(m.group(1).upper() if m else "", []).append(f)
        self.cache = {}

    def font(self, t):
        """A font that has every letter of t (checked against its missing-letter box)."""
        c = [script(x) for x in t if x.isalpha()]
        k = max(set(c), key=c.count) if c else "LATIN"
        k = {"CJK": "CJK", "HIRAGANA": "CJK", "KATAKANA": "CJK", "HANGUL": "CJK"}.get(k, k)
        pool = [
            f
            for n, v in self.by.items()
            if n and k not in ("LATIN", "CYRILLIC", "GREEK") and (n.startswith(k[:5]) or k == "CJK" and "CJK" in n)
            for f in v
        ] or self.by.get("", [])
        for _ in range(8):
            f = self.r.choice(pool)
            if f not in self.cache:
                try:
                    q = ImageFont.truetype(f, EM)
                    self.cache[f] = (q, bytes(q.getmask("\U0010fffe")))
                except Exception:
                    self.cache[f] = None
            if self.cache[f]:
                q, miss = self.cache[f]
                if all(bytes(q.getmask(x)) != miss for x in set(t) if x != " " and not unicodedata.combining(x)):
                    return q
        return None

    def line(self):
        r, self.frame, self.slip, self.pale, self.after = (
            self.r,
            None,
            False,
            None,
            None,
        )  # a form's boxes, a receipt's fading: that line's only
        if r.random() < 0.5:  # Ethiopic
            if self.am and r.random() < 0.08:
                t = self.T.clean(r.choice(self.am))
                a = self.hand(t) if t else None
                h = True
            else:
                g = gen.Gen.line(self)
                if g is None or g[0] is None:
                    return None
                a, t, h = g
            if eth(t) >= 0.3 * len(t.replace(" ", "")):
                self.kind = "ethiopic-hand" if h else "ethiopic-print"
                return a, t, h
            self.kind = "latin-digits"
            return a, t, h
        l = r.choice(self.langs)
        t = r.choice(self.tx[l])
        if eth(t):
            return None
        w = t.split()
        t = " ".join(w[: r.randint(1, 9)])
        self.kind = l
        if t.isascii() and r.random() < 0.5:
            p = r.choice(self.F.lat)
            if set(t) - {" "} <= self.F.has[p]:
                return hand_line(self.F, None, t, r, self.rng, "pen"), t, True
        f = self.font(t)
        if f is None:
            return None
        x0, y0, x1, y1 = f.getbbox(t, anchor="ls")
        if x1 - x0 < 4 or y1 - y0 < 4 or x1 - x0 > 5000 or y1 - y0 > EM * 2.6:
            return None
        im = Image.new("L", (x1 - x0 + 2 * EM, max(EM * 3, y1 - y0 + EM)))
        b = (im.height - (y1 - y0)) // 2
        ImageDraw.Draw(im).text((EM - x0, b - y0), t, 255, font=f, anchor="ls")
        return np.asarray(im, np.float32) / 255, t, False


def work(a):
    n, seed, held = a
    g, x, k, t = Others(seed, held), [], [], []
    while len(x) < n:
        p, _, s = g.sample()
        x.append(p)
        k.append(g.kind)
        t.append(s)
    return x, k, t


if __name__ == "__main__":
    import multiprocessing as mp

    n, w, seed, held = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), len(sys.argv) > 6
    with mp.Pool(w) as p:
        q = p.map(work, [(n // (w * 3) + 1, seed + i, held) for i in range(w * 3)], chunksize=1)
    x, k, t = (sum((v[i] for v in q), []) for i in range(3))
    np.savez(
        sys.argv[2],
        px=np.concatenate(x, 1),
        w=np.array([a.shape[1] for a in x], np.int32),
        k=np.array(k),
        t=np.array(t),
    )
    e = sum(v.startswith("eth") for v in k)
    print(len(x), "lines,", e, "Ethiopic,", len(set(k)), "kinds")
    import collections

    print(collections.Counter(k).most_common(25))
