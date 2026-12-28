"""What a page says, with the owner's corrections in it. The page, the lists and every download go through here, so they agree.

A run is a piece of writing in one place. Runs are counted inside their block in the order they are said:
  field  number, label, second, answer, then the options one after the other
  table  cell after cell, as the cells are listed
  others as listed
A correction is kept beside the page as read, never in it:
  {"3.0": {"text": "whole run"}}            the run was typed anew
  {"3.0": {"words": {"1": "one word"}}}     a word of it was; an empty text takes the word out
  {"3.0": {"as": "signature"}}              a person looked and it is a signature, or "nothing": no writing at all
  {"wrong": ["3", "3.0", "3.0.1"]}          marked as wrong and not yet put right: a question, a piece, a word
"""

import copy
import re

UNSURE = 0.80  # under this a word is doubtful, as the reader itself counts
MARK = {"unsure": "[?]", "wrong": "[wrong]"}
KINDS = ("signature", "nothing")  # what a piece can be when it is not words


def runs(b):
    if b["type"] == "field":
        return b["number"] + b["label"] + b["second"] + b["answer"] + [r for o in b["options"] for r in o["runs"]]
    if b["type"] == "table":
        return [r for c in b["cells"] for r in c["runs"]]
    return b["runs"]


def widths(ws):
    return [sum(0.5 if c in ".,:;'!|/()-፡።፣" else 1 for c in w) or 0.1 for w in ws]


def shares(ws):
    """Where each word would stand in a run of length 1, by its letters alone."""
    k = widths(ws)
    total = sum(k) + 0.6 * (len(ws) - 1)
    at, t = [], 0.0
    for v in k:
        at.append((t / total, (t + v) / total))
        t += v + 0.6
    return at


def spread(box, ws):
    x0, x1 = box[0], box[2]
    return [[round(x0 + a * (x1 - x0), 1), round(x0 + b * (x1 - x0), 1)] for a, b in shares(ws)] if ws else []


def written(w):
    return any(x.isalnum() for x in w)


def ethiopic(t):
    return any("\u1200" <= c <= "\u139f" or "\u2d80" <= c <= "\u2ddf" for c in t)


def fixed(page, fixes):
    """The page as it is to be shown. A corrected word is [text, 1, what was read]; a corrected run says so and keeps what was read."""
    p = copy.deepcopy(page)
    n = 0
    bad = set(fixes.get("wrong", []))
    for i, b in enumerate(p["blocks"]):
        if str(i) in bad:
            b["wrong"] = True
        for j, r in enumerate(runs(b)):
            r["run"] = j
            if f"{i}.{j}" in bad or str(i) in bad and any(r is a for a in b.get("answer", [])):
                r["wrong"] = True
            elif w := sorted(int(k.split(".")[2]) for k in bad if k.startswith(f"{i}.{j}.")):
                r["wrong"] = w
            f = fixes.get(f"{i}.{j}")
            if not f:
                continue
            was = r["text"]
            n += 1
            if "as" in f:
                r["words"], r["as"] = [], f["as"]
            elif "text" in f:
                r["words"] = [[w, 1, was if k == 0 else ""] for k, w in enumerate(f["text"].split())]
            else:
                for k, t in f["words"].items():
                    if int(k) < len(r["words"]):
                        r["words"][int(k)] = [t, 1, r["words"][int(k)][0]]
            if len(r.get("at", [])) != len(r["words"]):
                r["at"] = spread(r["box"], [w[0] for w in r["words"]])
            r["text"] = " ".join(w[0] for w in r["words"] if w[0])
            r["read"], r["fixed"], r["unread"] = was, True, False
            r["conf"] = min([w[1] for w in r["words"]], default=1)
        b["block"] = i
        if signed(b):
            for r in b["answer"]:
                r["sign"] = True
    if n or bad:
        count(p)
    p["fixed"] = n
    p["wrong"] = len(bad)
    p["amounts"] = amounts(p)
    return p


def signed(b):
    """A line for a signature with ink on it: nothing there has to be read, so nothing there is doubtful."""
    return (
        b["type"] == "field"
        and b["sign"]
        and bool(b["answer"])
        and all(r["unread"] or r["conf"] < 0.9 for r in b["answer"])
        and not any(r.get("fixed") for r in b["answer"])
    )


def wrong(r, k=None):
    """Is this piece, or its word k, marked as wrong?"""
    w = r.get("wrong")
    return w is True or bool(w) and k in w


def count(p):
    """Words, doubtful and unread, counted as the reader counts them; a signature is not a word to check, nor is what is marked as wrong."""
    S = {id(r) for b in p["blocks"] if signed(b) for r in b["answer"]}
    R = [r for b in p["blocks"] for r in runs(b) if id(r) not in S]
    w = [(w[1], wrong(r, k)) for r in R for k, w in enumerate(r["words"]) if written(w[0])]
    bad = sum(c < UNSURE and not x for c, x in w)
    p.update(
        words=len(w),
        unsure=bad,
        unread=sum(bool(r["unread"]) and not wrong(r) for r in R),
        sure=round(100 * (1 - bad / len(w))) if w else 0,
    )


def keep(fixes, page, block, run, word, text, kind=None):
    """One more correction. ValueError when there is no such place. A word is counted as the page last showed it."""
    b = page["blocks"][block] if 0 <= block < len(page["blocks"]) else None
    R = runs(b) if b else []
    if not 0 <= run < len(R):
        raise ValueError
    k = f"{block}.{run}"
    f = fixes.get(k, {})
    text = " ".join(text.split())
    f = {x: dict(v) if isinstance(v, dict) else v for x, v in f.items()}
    if kind:
        f = {"as": kind}
    elif word is None:
        f = dict(text=text)
    elif "text" in f:
        w = f["text"].split()
        if not 0 <= word < len(w):
            raise ValueError
        w[word] = text
        f = dict(text=" ".join(x for x in w if x))
    else:
        if not 0 <= word < len(R[run]["words"]):
            raise ValueError
        f.setdefault("words", {})[str(word)] = text
        return unmark({**fixes, k: f}, block, run, word)
    return unmark({**fixes, k: f}, block, run)


def unmark(fixes, block, run, word=None):
    """What was put right is no longer marked: the question, the piece, and the word, or all words when they are counted anew."""
    gone = {str(block), f"{block}.{run}"}
    here = lambda k: k == f"{block}.{run}.{word}" if word is not None else k.startswith(f"{block}.{run}.")
    return marked(fixes, [k for k in fixes.get("wrong", []) if k not in gone and not here(k)])


def marked(fixes, keys):
    out = {k: v for k, v in fixes.items() if k != "wrong"}
    return {**out, "wrong": keys} if keys else out


def mark(fixes, page, block, run, word, on):
    """Marks a question, a piece or a word as wrong, or takes the mark away. Nothing has to be typed. ValueError when there is no such place."""
    B = page["blocks"]
    if not 0 <= block < len(B) or (run is None and B[block]["type"] != "field"):
        raise ValueError
    if run is not None:
        R = runs(fixed(page, fixes)["blocks"][block])
        if not 0 <= run < len(R) or (word is not None and not 0 <= word < len(R[run]["words"])):
            raise ValueError
    k = ".".join(str(v) for v in (block, run, word) if v is not None)
    old = [x for x in fixes.get("wrong", []) if x != k]
    return marked(fixes, [*old, k] if on else old)


def undo(fixes, block, run, word=None):
    k = f"{block}.{run}"
    out = {**fixes}
    f = out.pop(k, None)
    if f and word is not None and "words" in f:
        w = {a: b for a, b in f["words"].items() if a != str(word)}
        if w:
            out[k] = dict(words=w)
        return out
    return unmark(out, block, run)  # its words are counted as they were read


# ---- as text
def words(rs, marks=True):
    """[(text, kind)]: kind '' sure, 'unsure', 'unread', 'fixed', 'wrong'."""
    out = []
    for r in rs:
        if r.get("unread"):
            out.append(("[unread]", "unread"))
        if r.get("as") == "signature":
            out.append(("[signature]", "fixed"))
        for k, w in enumerate(r["words"]):
            if w[0]:
                bad, low = marks and wrong(r, k), marks and w[1] < UNSURE and written(w[0])
                out.append((w[0], "wrong" if bad else "fixed" if len(w) > 2 else "unsure" if low else ""))
    return out


def plain(rs, marks=True):
    return " ".join(w + MARK.get(k, "") for w, k in words(rs, marks))


def lines(c):
    """A cell's runs, line by line."""
    out, b = [], {0, *c.get("breaks", [])}
    for i, r in enumerate(c["runs"]):
        if i in b or not out:
            out.append([])
        out[-1].append(r)
    return out


STROKE = dict(text="/", conf=1, words=[["/", 1]], unread=False)


def question(b):
    return b["number"] + b["label"] + ([STROKE] if b["second"] and b["label"] else []) + b["second"]


def note(b):
    n = seen(b)
    return "[wrong]" if b.get("wrong") and n in ("[blank]", "[unclear]") else n


def seen(b):
    if b["answer"] and all(r.get("as") == "nothing" for r in b["answer"]):
        return "[blank]"
    if any(r.get("fixed") for r in b["answer"]):
        return ""
    if signed(b):
        return "[signature]"
    if b["blank"]:
        return "[blank]"
    if b.get("unclear") and not b["answer"]:
        return "[unclear]"  # no room seen for an answer: we do not claim there is none
    return ""


def tidy(t):
    return re.sub(r"[\s:፡፦፥/–—-]+(?=(\[\?\])?$)", "", t).strip()


def grid(t):
    """Rows of cells; a merged cell stands once, at its top left."""
    G = [[None] * t["n_cols"] for _ in range(t["n_rows"])]
    for c in t["cells"]:
        if c["row"] < t["n_rows"] and c["col"] < t["n_cols"]:
            G[c["row"]][c["col"]] = c
    return G


# ---- lines with an amount at their right end, as a receipt has them
AMOUNT = re.compile(
    r"[*#=]?\s*(?:(?:ETB|USD|Birr|Br|ብር)\.?\s*|[$€])?-?\d{1,3}(?:[,.\s]?\d{3})*[.,]\d{2}\s*(?:ETB|USD|Birr|Br|ብር)?\.?",
    re.I,
)
LOOSE = ("text", "item", "heading", "margin")


def amount(r):
    return not r["unread"] and bool(AMOUNT.fullmatch(r["text"].strip()))


def amounts(p):
    """{cols, rows} of the lines outside tables and questions that end in an amount, or None when there are fewer than three. A cell is a list
    of [block, run, first word, last word + 1]. "2 x 40.00" under a name is that name's quantity and price."""
    rows, name = [], None
    H = sorted(r["box"][3] - r["box"][1] for b in p["blocks"] for r in runs(b))
    h = H[len(H) // 2] if H else 1
    for i, b in enumerate(p["blocks"]):
        if b["type"] not in LOOSE or not b["runs"]:
            name = None
            continue
        *L, a = R = sorted(b["runs"], key=lambda r: r["box"][0])
        cell = lambda rs: [[i, r["run"], 0, len(r["words"])] for r in rs]
        if not amount(a) or max(r["box"][1] for r in R) >= min(r["box"][3] for r in R):
            name = b if len({round(r["box"][1] / h) for r in R}) == 1 else None
            continue
        item, many, each = cell(L), [], []
        W = [(r["run"], k, w[0]) for r in L for k, w in enumerate(r["words"]) if w[0]]
        one = lambda n: [[i, W[n][0], W[n][1], W[n][1] + 1]]
        if (
            len(W) >= 3
            and W[-2][2] in ("x", "X", "×")
            and re.fullmatch(r"[\d.,]+", W[-3][2])
            and re.search(r"\d", W[-1][2])
        ):
            many, each, item = one(-3), one(-1), [c for n in range(len(W) - 3) for c in one(n)]
            if not item and name and -0.5 * h < L[0]["box"][1] - name["runs"][0]["box"][3] < 1.2 * h:
                item = [[p["blocks"].index(name), r["run"], 0, len(r["words"])] for r in name["runs"]]
        rows.append([item, many, each, [[i, a["run"], 0, len(a["words"])]]])
        name = None
    if len(rows) < 3:
        return None
    if any(r[1] for r in rows):
        return dict(cols=["Item", "Quantity", "Price", "Amount"], rows=rows)
    return dict(cols=["Item", "Amount"], rows=[[r[0], r[3]] for r in rows])


def piece(p, c):
    """The words of one cell of these lines, as runs that hold just them."""
    out = []
    for b, r, x, y in c:
        q = runs(p["blocks"][b])[r]
        W = q["words"][x:y]
        out.append({**q, "words": W, "text": " ".join(w[0] for w in W if w[0])})
    return out


def box(b):
    return b.get("box") or [0, 0, 0, 0]


def ticked(o):
    return {None: "unknown", True: "yes", False: "no"}[o["on"]]
