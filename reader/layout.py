"""From read lines to a document: questions with their answers, tables as tables, titles, paragraphs, tick boxes, in reading order.

Everything here is geometry and punctuation. No word is added, changed or guessed; what was found and not read stays as `unread`.
"""

import re

import numpy as np
from indra_ocr.layout_post import split_blocks, table_html
from indra_ocr.order_post import BLOCK_CLASSES, xycut_blocks
from indra_ocr.rtl import is_rtl
from reading import COLON, Seg, is_eth
from ruled import Rules

ITEM = re.compile(r"^\(?(\d{1,2}(\.\d{1,2})*|[a-zA-Zሀ-ፐ])[.)/]?\)?$|^[•\-–▪*]$")  # "3." "(ሀ)" "•" standing alone
START = re.compile(r"^\(?(\d{1,2}(\.\d{1,2})*[.)]|[a-zA-Zሀ-ፐ][.)])\s*\S|^[•▪◦*·]\s*\S")
END = re.compile(r"[:፡፦፥]\s*[-–—_.]*\s*$|[:፡፦፥/]\s*[-–—]+\s*$")
SIGN = ("ፊርማ", "Signature", "signature", "ማኅተም", "ማህተም")
letters = lambda t: sum(c.isalpha() for c in t)
ASK = re.compile(
    r"\b(name|date|no|number|sex|gender|age|nationality|citizenship|address|city|town|region|state|zone|woreda|wereda|kebele|house|tel|telephone|phone|mobile|fax|e-?mail|occupation|profession|branch|amount|reason|purpose|grade|class|blood|signature|issue|issued|expiry|expires|birth|account|depositor|owner|holder|tin|vat|registration|licen[cs]e|passport|capital|contact|place|position|department|marital|status|title|education|height|weight|religion|bank|cheque|check|words|plate|chassis|engine|model|type|quantity|price|total|remark|remarks)\b",
    re.I,
)
# How Ethiopian papers end a question when they print no colon after it.
WORDS = "ስም ቀን ቁጥር ፊርማ አድራሻ ዕድሜ እድሜ ጾታ ፆታ ዜግነት ክልል ዞን ወረዳ ቀበሌ ከተማ ሥራ ስራ ደረጃ ስልክ ምክንያት መጠን ድምር ቦታ ሁኔታ ሃይማኖት ሀይማኖት በፊደል በአሃዝ ቅርንጫፍ ኢ-ሜይል ኢሜይል ኢሜል ካፒታል ዘርፍ ዓይነት አይነት ሞዴል ኃላፊነት ሙያ ተጠሪ ርዕስ ጉዳዩ ዋጋ ብዛት ክፍል መለያ ዓላማ ቆይታ ቋንቋ".split()
number = lambda t: (
    bool(re.fullmatch(r"[*(\-–]*\s*(ብር|Birr|ETB|Br\.?)?\s*[\d][\d,.\s]*[-/=%)]*", t.strip())) if t else False
)


# ---- where a line must be cut
def colons(s, ends=COLON):
    """Places after a question's own mark: 'ስም፡ ' 'Name/:- ' but not 11:45, not '፡፡', not old word-dividers in prose."""
    k = [(c, x) for c, x in s.toks for c in c]
    t = "".join(c for c, _ in k)
    out = []
    s.asks = {}
    if sum(c == "፡" for c in t) > 3 and "፡፡" not in t.replace(" ", ""):
        return []
    for i, c in enumerate(t):
        if c not in ends or i + 1 >= len(t) or t[i + 1] in COLON or i and t[i - 1] in COLON:
            continue
        j = i + 1
        while j < len(t) and t[j] in " -–—_./":
            j += 1
        if j >= len(t) or t[j] in COLON:
            continue
        if t[i - 1 : i].isdigit() and t[j].isdigit() and j == i + 1:
            continue
        a = t[:i]
        b = max((p for p, _ in out), default=0)
        if letters(a[b:]) >= 2 and i - b <= 48:
            out.append((j, (k[j - 1][1] + k[j][1]) / 2))
            s.asks[out[-1][1]] = (a[b:].strip(), c)
    return [x for _, x in out]


def slashes(s):
    """'ሙሉ ስም/Full Name': two languages, so two readers. The pieces are put together again afterwards."""
    k = [(c, x) for c, x in s.toks for c in c]
    out = []
    for i, (c, x) in enumerate(k):
        a, b = "".join(c for c, _ in k[max(0, i - 8) : i]), "".join(c for c, _ in k[i + 1 : i + 9])
        if (
            c == "/"
            and letters(a) >= 2
            and sum(q.isascii() and q.isalpha() for q in b) >= 2
            and not any(q.isdigit() for q in a[-1:] + b[:1])
        ):
            out.append(x)
    return out


def turns(s):
    """After 'Full Name' of a two-language question: where the English ends and the answer starts."""
    k = [(c, x) for c, x in s.toks for c in c]
    t = "".join(c for c, _ in k)
    m = re.match(r"^[^/]{2,40}/\s*[A-Za-z][A-Za-z.'’ \-]{1,30}?\s*[:.]?\s*(?=[ሀ-፼\d])", t)
    return [(k[m.end() - 1][1] + k[m.end()][1]) / 2] if m and 0 < m.end() < len(k) else []


def gap(ink, box, x, reach):
    """The emptiest place near x, seen in the picture: where to cut."""
    y0, y1 = int(max(0, box[1])), int(box[3]) + 1
    a, b = int(max(box[0], x - reach)), int(min(box[2], x + reach)) + 1
    q = ink[y0:y1, a:b]
    if q.shape[1] < 2:
        return x, 0
    c = q.sum(0)
    run, best = None, (0, x)
    for i, v in enumerate([*(c <= c.min()), False]):
        if v and run is None:
            run = i
        if not v and run is not None:
            n = i - run - 0.35 * abs(a + (i + run) / 2 - x)
            if n > best[0] or best[0] == 0:
                best = (n, a + (i + run) / 2, i - run)
            run = None
    return best[1], best[2] if c.min() == 0 and len(best) > 2 else 0


def starts(s, ink, h):
    """'18/12/2019   የደም ዓይነት/Blood': the next question begins after the widest gap before its stroke."""
    out = []
    for x in slashes(s):
        a, b = int(max(s.x0, x - 14 * h)), int(x)
        c = ink[int(max(0, s.y0)) : int(s.y1) + 1, a:b].any(0)
        z = np.flatnonzero(np.diff(np.concatenate(([0], c.astype(np.int8), [0]))))
        g = [(p, q) for p, q in zip(z[1:-1:2], z[2::2]) if q - p > 0.22 * h]
        if not g:
            continue
        p, q = max(g, key=lambda g: g[1] - g[0])
        w = sorted(q - p for p, q in g)
        m = w[len(w) // 2] if len(w) > 2 else 0.45 * h
        if (
            q - p > max(0.8 * h, 1.7 * m)
            and a + p - s.x0 > 0.8 * h
            and any(t[0][:1].isalnum() for t in s.toks if t[1] < a + p)
        ):
            out.append(a + (p + q) / 2)
    return out


def words(s):
    """Its words as [letters, x of the first, x of the last]."""
    w = []
    for c, x in s.toks:
        if not c.strip():
            w.append(None)
        elif not w or w[-1] is None:
            w.append([c, x, x])
        else:
            w[-1][0] += c
            w[-1][2] = x
    return [v for v in w if v]


def is_form(segs, r):
    """Does this paper ask questions? Its boxes say so, or three of its Amharic lines that begin like a question, or two if there are lines to
    write on. Running text has colons too, and in handwriting many a stroke is taken for one, or for a rule: there a line stays whole."""
    if r.ticks or r.tables or r.combs:
        return True
    v = [s for s in segs if s.ours]
    n = 0
    for s in v:
        c = colons(s)
        first = s.asks[c[0]][0] if c else s.text if END.search(s.text) else ""
        n += (
            bilingual(s.text)
            or bool(turns(s))
            or asks(s.text)
            and len(s.text) < 40
            or 0 < len(first.split()) <= 5
            and len(first) < 34
        )
    return n >= 3 and n >= 0.25 * len(v) or n >= 2 and len(r.write) > 1


def cuts(s, r, h, form=True):
    """Every x where this line holds two things."""
    if not s.toks and not s.text:
        return []
    H, out = min(s.h, 2.2 * h), []
    asked = any(q[1] < s.cy < q[3] for q, _ in r.ticks)  # beside tick boxes a question mark ends a question too
    s.ends = {}  # where a question was cut from its answer, and the mark it ends with
    c = colons(s, COLON + "?፧" if asked else COLON)
    if not form:
        c = c[:1] if c and asks(s.asks[c[0]][0]) else []
    for x in c:
        z = gap(r.ink, s.box, x, 0.55 * H)[0]
        out.append(z)
        s.ends[z] = s.asks[x][1]
    if (
        not c
    ):  # "ቤት::    ሰላም": four dots end a sentence, but before a wide gap, after a few words, they are a ':' read double
        k = [(d, x) for d, x in s.toks for d in d]
        m = re.match(r"[^:፡።]{3,34}?(::|፡፡|።)\s*(?=[^\s:፡።])", "".join(d for d, _ in k))
        if m and len(m.group().split()) <= 5 and letters(m.group()) > 2:
            x, w = gap(
                r.ink, s.box, (k[m.end(1) - 1][1] + k[m.end()][1]) / 2, 0.8 * (k[m.end()][1] - k[m.end(1) - 1][1])
            )
            if w > 0.75 * H:
                out.append(x)
                s.ends[x] = m.group(1)[0]
    if asked and not c:  # "ቋንቋ አማርኛ [ ]": the question has no mark of its own, but its words ask
        w = words(s)
        i = next((i for i in range(min(4, len(w) - 1), 0, -1) if asks(" ".join(v[0] for v in w[:i]))), 0)
        if i:
            z = gap(r.ink, s.box, (w[i - 1][2] + w[i][1]) / 2, 0.6 * h)[0]
            out.append(z)
            s.ends[z] = ""
    if not form:
        return out
    for x in turns(s):
        out.append(gap(r.ink, s.box, x, 0.55 * H)[0])
    for x0, x1, y in r.write:  # a line to write on starts where the question ends, and stops before the next one
        if s.y1 - 0.5 * H < y < s.y1 + 0.5 * H:
            for x, w in ((x0, 0.8), (x1, 0.5)):
                if s.x0 + 1.1 * H < x < s.x1 - 0.8 * H:
                    c, n = gap(r.ink, s.box, x, w * H)
                    if n > 0.1 * H:
                        out.append(c)
    out += starts(s, r.ink, h)
    for q, _ in r.ticks:
        if s.x0 < (q[0] + q[2]) / 2 < s.x1 and q[1] < s.cy < q[3]:
            out += [q[0] - 1, q[2] + 1]
    c = r.ink[int(max(0, s.y0)) : int(s.y1) + 1, int(max(0, s.x0)) : int(s.x1) + 1].any(0)
    z = np.flatnonzero(np.diff(np.concatenate(([1], c.astype(np.int8), [1]))))  # wide empty places
    for a, b in zip(z[::2], z[1::2]):
        if b - a > 1.7 * H and a > 0 and b < len(c):
            out.append(s.x0 + (a + b) / 2)
    return sorted(out)


def trim(ink, box):
    """The box drawn tight around its ink, so a small label and a tall answer each fill the reader's 32 pixels."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    Y0, Y1 = int(max(0, y0 - 0.25 * h)), int(min(ink.shape[0], y1 + 0.25 * h))
    q = ink[Y0:Y1, int(max(0, x0)) : int(x1) + 1]
    if not q.any():
        return None
    xs = np.flatnonzero(q.any(0))
    m = q[int(y0) - Y0 if y0 >= Y0 else 0 : int(y1) - Y0 + 1]
    p = m.sum(1).astype(float)
    ys = np.flatnonzero(p > 0.03 * p.max()) if p.max() else []
    if not len(ys):
        return None
    a, b = int(max(0, y0)) + ys[0], int(max(0, y0)) + ys[-1] + 1
    return [int(max(0, x0)) + xs[0], float(a), int(max(0, x0)) + xs[-1] + 1.0, float(max(b, a + 4))]


SPLINTER = re.compile(
    r"^[\W_]*(?:[/|1lIVi][\W_]*)?(?=[A-Z][a-z])|^[\W_]+"
)  # what a cut stroke leaves in front of 'Full Name'


def asked(g, mark):
    """The front piece of a cut at a question's mark is that question. Cut so close, its two dots are often read as four."""
    if not mark:
        g.asked = True
        return
    if mark not in COLON:
        mark = ":"
    if END.search(g.text) and g.text[-1:] in "-–—_.":
        g.asked = True
        return  # "ስም፡-" is a mark that was read right
    t = g.text.rstrip(COLON + "። ")
    n = len("".join(t.split()))
    if letters(t) >= 2:
        g.sure, g.text, g.asked = [*g.sure[:n], 1.0], t + mark, True


def part(g, xs):
    """A line in another language cut between its words, by the places its letters have. Nothing is read again and no letter changes."""
    k = [(c, x) for c, x in g.toks for c in c]
    q, a = [], 0
    for x in sorted(xs):
        i = sum(v < x for _, v in k)
        w = [
            j for j in range(max(1, i - 3), min(len(k), i + 4)) if k[j][0] == " " or k[j - 1][0] == " "
        ]  # the nearest place between two words
        i = min(w, key=lambda j: abs(j - i)) if w else 0
        if i > a:
            q.append(k[a:i])
            a = i
    q = [v for v in [*q, k[a:]] if any(c.strip() for c, _ in v)]
    key = "".join(g.text.split())
    out, n = [], 0
    if len(q) < 2 or "".join(c for v in q for c, _ in v if c.strip()) != key:
        return [g]
    for v in q:
        x = [x for c, x in v if c.strip()]
        m = len(x)
        o = Seg(
            [g.x0 if not out else min(x) - 0.3 * g.h, g.y0, g.x1 if n + m == len(key) else max(x) + 0.3 * g.h, g.y1],
            " ".join("".join(c for c, _ in v).split()),
            g.conf,
            v,
            g.sure[n : n + m],
        )
        n += m
        o.fixed, o.src = True, g.src
        out.append(o)
    return out


def split(ocr, s, segs, r, h, rounds=3, form=True):
    """Cut lines and read the pieces again. A cut that makes the reading less sure is taken back, unless a table wall made it.
    At a stroke between two languages both pieces keep the stroke, so no letter is lost, and are one question again afterwards."""
    done = []
    for i, g in enumerate(segs):
        g.src = i
    for n in range(rounds):
        jobs, new = [], []
        for g in segs:
            if getattr(g, "comb", 0):
                done.append(g)
                continue
            if g.fixed:
                done += (
                    part(g, [*(cuts(g, r, h) if form else []), *getattr(g, "wall", [])])
                    if g.toks and not g.rtl
                    else [g]
                )
                continue
            q = cuts(g, r, h, form) if not getattr(g, "bi", 0) or n else []
            marks = {round(x): m for x, m in getattr(g, "ends", {}).items()} if q else {}
            c = {round(x): (x, x, 0) for x in [*q, *getattr(g, "wall", [])]}
            H = min(g.h, h)
            if form and not getattr(g, "bi", 0):
                for x in slashes(g):
                    if all(abs(x - y) > 0.4 * h for y in c):
                        c[round(x)] = (
                            gap(r.ink, g.box, x + 0.25 * H, 0.25 * H)[0],
                            gap(r.ink, g.box, x - 0.25 * H, 0.25 * H)[0],
                            1,
                        )
            c = [v for _, v in sorted(c.items()) if g.x0 + 0.2 * h < v[0] < g.x1 - 0.2 * h]
            q, a, k, e = [], g.x0, 0, []
            for end, start, kind in [*c, (g.x1, g.x1, 0)]:
                if end - a < 0.25 * h:
                    continue
                b = trim(r.ink, [a, g.y0, end, g.y1])
                if (
                    b
                    and (b[2] - b[0] > 0.15 * h or b[3] - b[1] > 0.5 * h)
                    and not any(
                        t[0][0] - 3 < (b[0] + b[2]) / 2 < t[0][2] + 3 and t[0][1] < (b[1] + b[3]) / 2 < t[0][3]
                        for t in r.ticks
                    )
                ):
                    q.append((b, k))
                    e.append(marks.get(round(end)))
                a, k = start, kind
            if len(q) > 1 or q and c and r.ticks:
                jobs.append((g, len(new), len(q), [k for _, k in q], e))
                new += [b for b, _ in q]
            else:
                done.append(g)
        if not jobs:
            segs = []
            break
        got = ocr.read(s, [[*b, 1.0] for b in new])
        segs = []
        for g, a, m, kind, ends in jobs:
            p = got[a : a + m]
            c = float(np.average([x.conf for x in p], weights=[max(1, len(x.text)) for x in p]))
            if (
                c < g.conf - 0.12 and not getattr(g, "wall", []) and g.eth and g.toks
            ):  # the whole line read better: keep that reading, cut in the same places
                e = [(p[i].x1 + p[i + 1].x0) / 2 for i in range(m - 1)]
                q = [[] for _ in p]
                for t in g.toks:
                    q[sum(t[1] > x for x in e)].append(t)
                for x, t in zip(p, q):
                    x.text, x.conf, x.toks, x.eth = (
                        " ".join("".join(c for c, _ in t).split()),
                        g.conf,
                        t,
                        any(is_eth(c) for c, _ in t),
                    )
                    x.sure = [g.conf] * len("".join(x.text.split()))
                p = [x for x in p if x.text]
                kind = [0 if not k else 2 for k in kind]
            if len(p) == len(ends):
                for x, e in zip(p, ends):
                    if e is not None:
                        asked(x, e)
            out = []
            for x, k in zip(p, kind):
                x.src = g.src
                if k == 1 and out and x.text and out[-1].text:
                    l = out[-1]
                    t = re.sub(r"\s*[/|]\W*\w?$", "", l.text).rstrip(" /")
                    l.sure, l.text = l.sure[: len("".join(t.split()))], t
                    z = SPLINTER.match(x.text)
                    z = len("".join(z.group().split())) if z else 0
                    key = "".join(x.text.split())
                    x.text = x.text[len(x.text) - len(SPLINTER.sub("", x.text)) :]
                    x.sure = x.sure[z:]
                    e = END.search(l.text)
                    out[-1] = l.join(x, "/") if not e else l
                    if e:
                        out.append(x)
                        continue
                    out[-1].bi = True
                    q = [t for t in l.toks if t[0] != "/"]
                    w = [t for t in x.toks if not q or t[1] > q[-1][1]]
                    while w and not w[0][0][:1].isalpha():
                        w = w[1:]
                    out[-1].toks = q + [("/", (q[-1][1] + w[0][1]) / 2)] + w if q and w else []
                else:
                    out.append(x)
            segs += out
    return done + segs


LEADER = re.compile(r"[-_.…–—‐‑]{3,}")  # a line to write on, typed as dashes or dots


def split_exact(segs, r, h, form=True):
    """The same cuts for text that came with the file: letters go to the side they stand on, and nothing is read."""
    out, some = [], []
    for g in segs:
        g.leads = False
        if g.fixed:
            some.append(g)
            continue
        k = []
        at = {}
        for c, x in g.toks:  # bold made by printing a word twice is one word
            if c.strip() and any(abs(x - v) < 0.12 * h for v in at.get(c, [])):
                continue
            at.setdefault(c, []).append(x)
            k += [(d, x) for d in c]
        t = "".join(c for c, _ in k)
        a = 0
        for m in [*LEADER.finditer(t), None]:
            q = k[a : m.start() if m else None]
            a = m.end() if m else a
            w = " ".join("".join(c for c, _ in q).split())
            if not any(c.isalnum() for c in w):
                continue
            x = [v for c, v in q if c.strip()]
            n = Seg(
                [max(g.x0, min(x) - 0.3 * h), g.y0, min(g.x1, max(x) + 0.3 * h), g.y1],
                w,
                1.0,
                q,
                None,
                any(map(is_eth, w)),
            )
            n.leads = m is not None
            n.wall = [v for v in getattr(g, "wall", []) if n.x0 < v < n.x1]
            some.append(n)
    segs = some
    for i, g in enumerate(segs):
        g.src = i
        if g.fixed:
            out += part(g, [*(cuts(g, r, h) if form else []), *getattr(g, "wall", [])]) if g.toks and not g.rtl else [g]
            continue
        c = [x for x in cuts(g, r, h, form) if g.x0 < x < g.x1] + getattr(g, "wall", [])
        q = [[] for _ in range(len(c) + 1)]
        e = sorted(c)
        for t in g.toks:
            q[sum(t[1] > x for x in e)].append(t)
        q = [t for t in q if any(c.strip() for c, _ in t)]
        if len(q) < 2:
            out.append(g)
            continue
        for t in q:
            x = [v for c, v in t if c.strip()]
            n = Seg(
                [max(g.x0, min(x) - 0.3 * h), g.y0, min(g.x1, max(x) + 0.3 * h), g.y1],
                " ".join("".join(c for c, _ in t).split()),
                1.0,
                t,
                None,
                any(is_eth(c) for c, _ in t),
            )
            n.src = i
            n.leads = g.leads and t is q[-1]
            out.append(n)
    return out


# ---- the page put together
def rows(segs):
    """Pieces that stand side by side, top to bottom; inside a row from left to right."""
    out = []
    for s in sorted(segs, key=lambda s: s.cy):
        for r in out[-6:][::-1]:
            m = float(np.median([q.cy for q in r]))
            t = min(s.h, float(np.median([q.h for q in r])))
            if abs(s.cy - m) < 0.55 * t and not any(
                min(s.x1, q.x1) - max(s.x0, q.x0) > 0.4 * min(s.x1 - s.x0, q.x1 - q.x0) for q in r
            ):
                r.append(s)
                break
        else:
            out.append([s])
    for r in out:
        r.sort(key=(lambda s: -s.x1) if any(s.rtl for s in r) and not any(s.ours for s in r) else (lambda s: s.x0))
    return sorted(out, key=lambda r: float(np.mean([q.cy for q in r])))


def bilingual(t):
    """'ጾታ/Sex': an Amharic word, a stroke, its English. The way cards print a question without a colon."""
    m = re.match(r"^([^/]{2,46})/\s*([A-Za-z0-9][A-Za-z0-9.'’ \-]{1,40})\s*[/:፡\-. ]*$", t.strip())
    return bool(m and sum(map(is_eth, m.group(1))) >= 2 and letters(m.group(2)) >= 2)


FIRST = (
    "ክፍለ የትውልድ የቤት የመታወቂያ የስልክ የግብር የንግድ የእናት የአባት የአያት የሂሳብ የሒሳብ የጋብቻ የትምህርት ኢ-ሜይል".split()
)  # and those that open a two-word question


def asks(t):
    """A few Amharic words, the last of which is one that forms ask by; one stray letter at the end is a misread mark."""
    w = re.sub(r"^\W*\d*[.)]?\s*", "", t).strip(" :፡.-/").split()
    return 0 < len(w) < 6 and any(w[-1] == q or w[-1][:-1] == q or w[-1] == "የ" + q for q in WORDS)


MONEY = re.compile(r"\d{1,3}(?:[.,]\s?\d{3})+[\s.,]{1,2}\d{2}")
LONG = re.compile(r"ስልክ|ቁጥር|ሞባይል|\bTel|\bPhone|\bMobile|\bNo\b|\bAccount|\bTIN\b", re.I)


def figures(s, asked=""):
    """Points and spaces inside a figure put right where only one meaning is left: 1.940 00 is 1,940.00, and a telephone or account number
    written figure by figure is one number. No figure is ever added, dropped or changed."""
    t = s.text
    k = [v for c, v in zip("".join(t.split()), s.sure) if c.isdigit()]
    d = re.sub(r"\D", "", t)
    if len(k) != len(d):
        return
    if MONEY.fullmatch(t):
        n = f"{int(d[:-2]):,}.{d[-2:]}"
        ok = re.sub(r"\D", "", n) == d
    elif (
        re.fullmatch(r"\d[\d ]+\d", t)
        and " " in t
        and len(d) >= 6
        and (LONG.search(asked) or re.fullmatch(r"\d( \d)+", t))
    ):
        n, ok = d, True
    else:
        return
    if ok:
        q = iter(k)
        s.sure = [next(q) if c.isdigit() else 1.0 for c in n]
        s.text = n


def run(s):
    return dict(
        text=s.text,
        box=[round(v, 1) for v in s.box],
        conf=round(s.conf, 3),
        eth=s.eth,
        words=[[w, round(c, 3)] for w, c in s.words()],
        unread=not s.text,
    )


def tables(r, segs):
    """Pieces into cells. Returns the table blocks and the pieces left over."""
    out, rest = [], list(segs)
    for t in r.tables:
        nr, nc = max(c[2] for c in t), max(c[4] for c in t)
        held = {i: [] for i in range(len(t))}
        left = []
        for s in rest:
            x = (s.x0 + s.x1) / 2
            i = next((i for i, c in enumerate(t) if c[0][0] <= x <= c[0][2] and c[0][1] <= s.cy <= c[0][3]), None)
            (held[i] if i is not None else left).append(s)
        if sum(map(bool, held.values())) < 2:
            continue
        rest = left
        cells = []
        for i, (q, r0, r1, c0, c1) in enumerate(t):
            v = [s for w in rows(held[i]) for s in w]
            cells.append(
                dict(
                    row=r0,
                    col=c0,
                    rows=r1 - r0,
                    cols=c1 - c0,
                    runs=[run(s) for s in v],
                    breaks=[j for j in range(1, len(v)) if v[j].y0 > v[j - 1].cy],
                )
            )
        out.append(
            dict(
                type="table",
                box=[float(v) for v in Rules.around(t)],
                n_rows=nr,
                n_cols=nc,
                head=1,
                cells=sorted(cells, key=lambda c: (c["row"], c["col"])),
            )
        )
    return out, rest


def loose_table(block):
    """A table without printed walls, from Indra's own table geometry; the pieces go through it as numbers."""
    b = np.float32([s.box for s in block])
    h = table_html(b, [f"\u241f{i}\u241f" for i in range(len(block))])
    cells = []
    n = 0
    ids = lambda t: [block[int(i)] for i in re.findall("\u241f(\\d+)\u241f", t)]
    before = ids(h.split("<table>")[0])
    for r, tr in enumerate(re.findall(r"<tr>(.*?)</tr>", h, re.S)):
        c = 0
        for m in re.finditer(r"<t[dh](?: colspan=\"(\d+)\")?>(.*?)</t[dh]>", tr, re.S):
            k = int(m.group(1) or 1)
            cells.append(dict(row=r, col=c, rows=1, cols=k, runs=[run(s) for s in ids(m.group(2))], breaks=[]))
            c += k
            n = max(n, c)
    return before, dict(
        type="table",
        box=[float(v) for v in (*b[:, :2].min(0), *b[:, 2:].max(0))],
        n_rows=max((c["row"] for c in cells), default=0) + 1,
        n_cols=n,
        head=1,
        cells=cells,
    )


def fields(row, r, h):
    """One row of a form: [('field', number, label pieces, answer pieces, options)] and what is left as plain text."""
    out, cur, num = [], None, []
    for i, s in enumerate(row):
        if s.role == "label":
            if (
                cur
                and not cur["answer"]
                and not cur["options"]
                and s.x0 - cur["label"][-1].x1 < 0.9 * h
                and not END.search(cur["label"][-1].text)
            ):
                cur["label"].append(s)
                continue
            cur = dict(number=num, label=[s], answer=[], options=[])
            num = []
            out.append(cur)
        elif (
            ITEM.match(s.text) and i + 1 < len(row) and (i == 0 or row[i + 1].role == "label" and not s.text.isdigit())
        ):
            num = [s]
            cur = None
        elif s.role == "option":
            if cur is None:
                cur = dict(number=num, label=[], answer=[], options=[])
                num = []
                out.append(cur)
            if cur["options"] and cur["options"][-1][2] == s.tick[1]:
                cur["options"][-1][0].append(s)
            else:
                cur["options"].append(([s], *s.tick))
        elif cur is not None:
            cur["answer"].append(s)
        else:
            out.append(dict(number=num, plain=[s]))
            num = []
    if num:
        out.append(dict(number=[], plain=num))
    return out


def options(R, r, h):
    """Each tick box takes the words beside it. On which side they stand is told row by row: where the words of a row end with a box,
    the box follows its words; where they end with words, it goes before them. Only a question may stand before the first box. A row that
    can be read both ways goes by which words are clearly nearer, then by the other rows; if that does not tell, no box is called ticked."""
    ask = lambda s: bool(
        END.search(s.text)
        or s.text.rstrip()[-1:] in "?፧"
        or getattr(s, "asked", 0)
        or asks(s.text)
        or bilingual(s.text)
        and ASK.search(s.text.split("/", 1)[-1])
    )
    todo, said = [], []
    for w in R:
        q = sorted(
            (
                t
                for t in r.ticks
                if any(
                    s.text and min(t[0][3], s.y1) - max(t[0][1], s.y0) > 0.4 * min(t[0][3] - t[0][1], s.h) for s in w
                )
                and not any(t[0] == k[0] for v in todo for k in v[1])
            ),
            key=lambda t: t[0][0],
        )
        if not q:
            continue
        T = [s for s in w if s.text and not s.role]
        e = [-1e9, *[t[0][0] for t in q], 1e9]
        mid = [
            [s for s in T if e[i] < (s.x0 + s.x1) / 2 < e[i + 1]] for i in range(len(q) + 1)
        ]  # the words between two boxes, and before and after all
        a, z = mid[0][-1:], mid[-1][:1]
        a = a if a and q[0][0][0] - a[0].x1 < 2 * h else []
        z = z if z and z[0].x0 - q[-1][0][2] < 2 * h else []
        before = bool(a) and not ask(a[0])
        after = bool(z) and not END.search(z[0].text)
        near = [
            (v[0].x0 - q[i - 1][0][2], q[i][0][0] - v[-1].x1) for i, v in enumerate(mid) if 0 < i < len(q) and v
        ] or ([(z[0].x0 - q[-1][0][2], q[0][0][0] - a[0].x1)] if before and after else [])
        l, k = (float(np.median([max(1.0, n[j]) for n in near])) for j in (0, 1)) if near else (1.0, 1.0)
        close = "before" if l < 0.6 * k else "after" if k < 0.6 * l else None
        side = "before" if after and not before else "after" if before and not after else None
        if side and close and side != close:
            side = None
        elif not side:
            side = close
        if side and len(q) + len(near) > 1:
            said.append(side)
        todo.append((w, q, mid, side))
    for w, q, mid, side in todo:
        if side is None and len(set(said)) == 1:
            side = said[0]
        if (
            side == "before"
            and mid[0]
            and q[0][0][0] - mid[0][-1].x1 < 2 * h
            and letters(mid[0][-1].text) >= 2
            and not mid[0][-1].rtl
        ):  # what stands before the first box asks
            s = mid[0][-1]
            s.role = "label"
            if s.text.rstrip()[-1:] in COLON + "።" and not s.fixed:
                asked(s, s.text.rstrip()[-1:])
        for i, (b, on) in enumerate(q):
            v = [s for s in mid[i + 1 if side != "after" else i]]
            v = v if side != "after" else v[::-1]
            x = b[2] if side != "after" else b[0]
            for s in v:
                d = s.x0 - x if side != "after" else x - s.x1
                if d > (2 if x in (b[0], b[2]) else 0.8) * h or END.search(s.text) or side == "after" and ask(s):
                    break
                s.role, s.tick = "option", (on if side else None, b)
                x = s.x1 if side != "after" else s.x0


def above(R):
    """One-letter boxes without words beside them belong to the question over them."""
    for i, w in enumerate(R):
        if len(w) and getattr(w[0], "comb", 0) and i:
            a = [
                s
                for s in R[i - 1]
                if s.text
                and letters(s.text) > 2
                and s.x0 < w[0].x1
                and s.x1 > w[0].x0 - 2 * w[0].h
                and w[0].y0 - s.y1 < 1.2 * w[0].h
            ]
            if a and a[-1] is R[i - 1][-1]:
                a[-1].role = "label"
                R[i - 1] += [w.pop(0)]
    return [w for w in R if w]


def column(R, h):
    """Questions set in a column of their own, answers in the next. Drawn small, their ':' is easily read as '::' or '።', which would end a
    sentence, or as a letter. A column where most pieces are short, end with such a mark and have an answer beside them asks questions."""
    mark = lambda s: s.role == "label" or s.text.rstrip()[-1:] in COLON + "።"
    short = lambda s: len(s.text.split()) <= 5 and len(s.text) < 40 and letters(s.text) > 1
    P = [
        (p, q)
        for w in R
        for p, q in zip(w, w[1:])
        if p.text
        and q.text
        and p.role in ("", "label")
        and q.role == ""
        and not p.rtl
        and q.x0 - p.x1 > -0.3 * h
        and not number(p.text)
    ]
    for a, b in P:
        v = [p for p, q in P if abs(p.x0 - a.x0) < 0.7 * h and abs(q.x0 - b.x0) < 1.2 * h]
        n = sum(mark(p) and short(p) for p in v)
        if n < 3 or n < 0.6 * len(v):
            continue
        for p in v:
            if p.role or not (short(p) and (mark(p) or n >= 0.75 * len(v))):
                continue
            if mark(p) and not p.fixed:
                asked(p, p.text.rstrip()[-1:])
            p.role = "label"


def label_marks(segs, r, h, form=None):
    """Which pieces are questions. On a form (told, or seen by three clear ones) words that forms ask by are enough."""
    R = rows(segs)
    options(R, r, h)
    for row in R:
        for i, s in enumerate(row):
            t = s.text.strip()
            if s.role or not t or letters(t) < 2 or len(t) > 60 or s.rtl:
                continue
            nxt = row[i + 1] if i + 1 < len(row) else None
            rule = any(
                -0.6 * h < x0 - s.x1 < 1.3 * h and abs(y - s.y1) < 0.7 * h for x0, x1, y in r.write
            )  # an empty line to write on begins here
            comb = nxt is not None and getattr(nxt, "comb", 0)
            if t[-1] in "?፧" and any(q.role == "option" for q in row[i + 1 :]):
                s.role = "label"
            elif getattr(s, "leads", False) and len(t) < 60 or getattr(s, "asked", False):
                s.role = "label"
            elif END.search(t) and not t.rstrip().endswith(("፡፡", "::")):
                s.role = "label"
            elif bilingual(t) and (nxt is not None or rule or ASK.search(t.split("/", 1)[-1])):
                s.role = "label"
            elif rule and s.x1 - s.x0 < 14 * h and (nxt is None or nxt.x0 - s.x1 < 25 * h):
                s.role = "label"
            elif comb:
                s.role = "label"
            elif (
                nxt is not None
                and len(row) == 2
                and number(nxt.text)
                and nxt.x0 - s.x1 < 12 * h
                and not number(t)
                and letters(t) >= 3
            ):
                s.role = "label"  # Total ........ 1,250.00
    column(R, h)
    for row in R:  # prose has colons too: a long run of words after one, on no line to write on, is a sentence
        for i, s in enumerate(row[:-1]):
            if (
                s.role == "label"
                and not bilingual(s.text)
                and not asks(s.text)
                and len(row[i + 1].text.split()) > 5
                and not any(abs(x0 - s.x1) < 1.5 * h and abs(y - s.y1) < 0.7 * h for x0, x1, y in r.write)
            ):
                s.role = ""
    for (
        row
    ) in R:  # "ዜግነት፡ ኢትዮጵያዊት:": an answer in a hand hard to read, its last stroke taken for the mark, asks nothing
        for i, (a, s) in enumerate(zip(row, row[1:]), 1):
            if (
                a.role == s.role == "label"
                and s.conf < 0.9
                and END.search(s.text)
                and not getattr(s, "asked", 0)
                and not asks(s.text)
                and not bilingual(s.text)
                and s.x0 - a.x1 < 14 * h
                and (i + 1 == len(row) or row[i + 1].role == "label")
                and not any(abs(x0 - s.x1) < 1.5 * h and abs(y - s.y1) < 0.7 * h for x0, x1, y in r.write)
            ):
                s.role = ""
    if form or form is None and sum(s.role == "label" for s in segs) >= 3:
        for row in R:
            for i, s in enumerate(row):
                if (
                    not s.role
                    and s.text
                    and asks(s.text)
                    and i + 1 < len(row)
                    and row[i + 1].x0 - s.x1 < 14 * h
                    and row[i + 1].role != "label"
                ):
                    s.role = "label"
    return R


def mend(segs, h):
    """Pieces of one line that turned out to be neither question nor answer are one line again."""
    out = []
    for row in rows(segs):
        lab = False
        for s in row:
            p = out[-1] if out else None
            lab = lab or s.role == "label"
            if (
                not lab
                and p is not None
                and not s.role
                and not p.role
                and p.text
                and s.text
                and getattr(s, "src", -1) == getattr(p, "src", -2)
                and s.fixed == p.fixed
                and (s.fixed or 0 <= s.x0 - p.x1 + 0.5 * h < 1.6 * h)
            ):
                out[-1] = p.join(s)
            else:
                out.append(s)
    return out


def under(segs, h):
    """The second language of a question, printed small under the first: joined to it."""
    L = [s for s in segs if s.role == "label"]
    gone = []
    for s in segs:
        if (
            s.role == "label"
            and END.search(s.text)
            or not s.text
            or any(map(is_eth, s.text))
            or sum(c.isalpha() for c in s.text) < 2
            or any(c.isdigit() for c in s.text)
        ):
            continue
        for l in L:
            if (
                l is not s
                and sum(map(is_eth, l.text)) >= 1
                and abs(l.x0 - s.x0) < 1.6 * h
                and -0.5 * h < s.y0 - l.y1 < 1.0 * h
                and not getattr(l, "second", None)
                and s.h < 1.3 * l.h
            ):
                l.second = s
                gone.append(s)
                break
    return [s for s in segs if not any(s is g for g in gone)]


AMOUNT = re.compile(r"[*=]?\s*\d[\d.,']*[.,]\d\d\W*")


def amounts(segs):
    """Amounts that stand alone at the end of their rows, each with the piece on its left. Three such rows make a bill; fewer say nothing."""
    out = {}
    for row in rows(list(segs)):
        if len(row) > 1 and AMOUNT.fullmatch(row[-1].text.strip()):
            i, j = (next(k for k, s in enumerate(segs) if s is x) for x in (row[-1], row[-2]))
            out[i] = j
    return out if len(out) > 2 else {}


def lines_to_blocks(ocr, segs, wh, h):
    """Plain writing: Indra's reading order and classes, paragraphs as they were set."""
    if not segs:
        return []
    b = np.float32([s.box for s in segs])
    n = sum(c.isalpha() for s in segs for c in s.text)
    m = sum(is_rtl(c) for s in segs for c in s.text)
    if m > n - m:
        b[:, [0, 2]] = wh[0] - b[:, [2, 0]]  # a right-to-left page is put in order in the mirror, as Indra does
    order, lay, _ = ocr.reading_order(b, [s.text for s in segs], wh)
    out = []
    blocks = split_blocks(order, lay[1]) if lay is not None else [[i] for i in order]
    kind = [BLOCK_CLASSES[int(lay[0][blk].sum(0).argmax())] if lay is not None else "Text" for blk in blocks]
    mate = {} if m > n - m else amounts(segs)
    for (
        i,
        j,
    ) in (
        mate.items()
    ):  # the price stays beside its goods, also where the finder took the prices for a column of their own
        p, q = (next(k for k, blk in enumerate(blocks) if x in blk) for x in (i, j))
        if "Table" in (kind[p], kind[q]):
            continue
        blocks[p] = [x for x in blocks[p] if x != i]
        at = [*blocks[q]].index(j) + 1
        blocks[q] = [*blocks[q][:at], i, *blocks[q][at:]]

    def plain(v, k):
        if k in ("Page-Header", "Page-Footer"):
            out.append(dict(type="margin", runs=[run(s) for s in v]))
            return
        cur = None
        for j, s in enumerate(v):
            head = k == "Section-Header" and len(s.text) < 90
            p = v[j - 1]
            mid = lambda q: (q.x0 + q.x1) / 2
            centred = j > 0 and abs(mid(s) - mid(p)) < 1.2 * h and abs(s.x0 - p.x0) > 0.5 * h and s.y0 > p.cy
            other = (
                j > 0
                and p.text
                and s.text
                and any(map(is_eth, p.text)) != any(map(is_eth, s.text))
                and s.y0 > p.cy
                and letters(s.text) > 3
            )
            fresh = (
                cur is None
                or head
                or centred
                or other
                or START.match(s.text)
                or v[j - 1].x1 < max(q.x1 for q in v) - 6 * h
                and len(v) > 2
                or s.x0 - v[j - 1].x0 > 1.2 * h
                and s.y0 > v[j - 1].cy
            )
            if j and not head and any(segs[a] is s and segs[c] is p for a, c in mate.items()):
                fresh = False
            if fresh:
                cur = dict(type="heading" if head else "item" if START.match(s.text) else "text", runs=[])
                out.append(cur)
            cur["runs"].append(run(s))

    for blk, k in zip(blocks, kind):
        v = [segs[i] for i in blk]
        if not v:
            continue
        if k == "Table" and len(v) > 3 and len({len(r) for r in rows(v)} - {1}):
            if sum(len(s.text.split()) > 4 for s in v) > 0.4 * len(
                v
            ):  # columns of running text, not a table: one column after the other
                for q in xycut_blocks(b[blk]):
                    plain([v[i] for i in q], "Text")
                continue
            first, t = loose_table(v)
            out += [dict(type="text", runs=[run(s)]) for s in first] + [t]
            continue
        plain(v, k)
    for q in out:  # a short line in the middle of the sheet, high up or large, is a title
        if q["type"] == "text" and len(q["runs"]) == 1:
            x0, y0, x1, y1 = q["runs"][0]["box"]
            t = q["runs"][0]["text"]
            if (
                abs((x0 + x1) / 2 - wh[0] / 2) < 0.07 * wh[0]
                and x1 - x0 < 0.75 * wh[0]
                and letters(t) > 3
                and (y1 < 0.3 * wh[1] or y1 - y0 > 1.35 * h)
                and not START.match(t)
            ):
                q["type"] = "heading"
        if "box" not in q:
            a = np.float64([x["box"] for x in q["runs"]])
            q["box"] = [float(v) for v in (*a[:, :2].min(0), *a[:, 2:].max(0))]
    return out


def compose(ocr, segs, r, wh, h, pics=(), typed=False):
    """The blocks of a page in reading order."""
    if not typed:  # text that came with the file is right as it is
        for s in segs:
            if not s.fixed:
                figures(s)
    T, rest = tables(r, segs)
    R = label_marks(rest, r, h)
    rest = mend(under(rest, h), h)
    R = above(rows(rest))
    F = []
    plain = []
    n_lab = sum(s.role == "label" for s in rest)
    form = n_lab >= 3 or n_lab and n_lab >= 0.25 * len(rest) or n_lab > 1 and len(r.write) > 4 or bool(r.ticks)
    if not form:
        for s in rest:
            s.role = ""
        blocks = lines_to_blocks(
            ocr, mend(rest, h), wh, h
        )  # one or two questions make no form: each stands in its line
    else:
        blocks, hold = [], []

        def flush():
            nonlocal hold
            if hold:
                blocks.extend(lines_to_blocks(ocr, hold, wh, h))
                hold = []

        for row in R:
            f = fields(row, r, h)
            if all("plain" in x for x in f):
                hold += [s for x in f for s in x["number"] + x["plain"]]
                continue
            flush()
            for k, x in enumerate(f):
                v = x["number"] + (
                    x.get("plain") or x["label"] + [s for s in x["answer"]] + [s for o in x["options"] for s in o[0]]
                )
                a = np.float64([s.box for s in v] + [o[2] for o in x.get("options", [])])
                box = [float(q) for q in (*a[:, :2].min(0), *a[:, 2:].max(0))]
                for s in x.get("answer", []):
                    if not typed and not s.fixed:
                        figures(s, " ".join(q.text for q in x["label"]))
                if "plain" in x:
                    blocks.append(dict(type="text", box=box, runs=[run(s) for s in x["number"] + x["plain"]]))
                    continue
                lab = [run(s) for s in x["label"]]
                two = [run(s.second) for s in x["label"] if getattr(s, "second", None)]
                after = f[k + 1] if k + 1 < len(f) else None
                after = (
                    min(
                        q.x0
                        for q in after["number"]
                        + (
                            after.get("plain")
                            or after["label"]
                            or [q for o in after["options"] for q in o[0]]
                            or x["label"]
                        )
                    )
                    if after
                    else 1e9
                )
                bare = not x["answer"] and not x["options"]
                blank = bare and (
                    not x["label"] or after - x["label"][-1].x1 > 1.5 * h or getattr(x["label"][-1], "leads", False)
                )
                sign = any(w in s.text for s in x["label"] for w in SIGN)
                blocks.append(
                    dict(
                        type="field",
                        box=box,
                        number=[run(s) for s in x["number"]],
                        label=lab,
                        second=two,
                        answer=[run(s) for s in x["answer"]],
                        options=[
                            dict(
                                runs=[run(s) for s in p], on=None if on is None else bool(on), box=[float(q) for q in b]
                            )
                            for p, on, b in x["options"]
                        ],
                        blank=blank,
                        unclear=bare and not blank,
                        sign=sign,
                    )
                )
        flush()
    for t in T:  # a table stands before the first block that begins below its middle and is not beside it
        m = t["box"]
        at = next(
            (
                i
                for i, b in enumerate(blocks)
                if b["box"][1] > m[1] + 0.5 * (m[3] - m[1])
                and min(b["box"][2], m[2]) - max(b["box"][0], m[0]) > 0
                or b["box"][1] > m[3] - 0.3 * h
            ),
            len(blocks),
        )
        blocks.insert(at, t)
    return blocks, form
