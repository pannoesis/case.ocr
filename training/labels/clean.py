"""Which real lines carry their own label? Sorts them into keep, repair and drop, for letters.py and words.py.

  python -m training.labels.clean score READER.pt [SECONDS]     lay every label on its picture; stops after SECONDS, goes on where it stopped
  python -m training.labels.clean sort                          the verdicts, and why          -> OUT/verdict.jsonl

  DATA=folder of train.jsonl, train.bin, train_labels.csv    OUT=folder for the results    SPLIT=train

A line is judged three ways, none of which asks that it be easy to read:
  sure    does its label fit better than strangers' text of the same length? Hard hands pass this too.
  swap    does another label of the same page fit better? Then the two change places, if both agree.
  worst   is one stretch as bad as a stranger's, in a hand that is otherwise read better than that?
"""

import collections
import csv
import json
import os
import re
import sys
import time
import zlib

import numpy as np
from scipy.optimize import linear_sum_assignment

from training.labels.align import Strangers, fit, frames, free, reader
from training.recogniser import real
from training.config import DATA as ALL, START

DATA, OUT, SPLIT = (
    os.environ.get("DATA", real.D),
    os.environ.get("OUT", f"{ALL}/labels"),
    os.environ.get("SPLIT", "train"),
)
real.D = DATA
CHARS = __import__("torch").load(START, weights_only=True)["chars"]
ID = {c: i + 1 for i, c in enumerate(CHARS)}


def tidy(s):
    """The label as the vocabulary can say it: no byte-order mark, no unknown sign, single spaces."""
    return real.norm("".join(c for c in s if c in ID or c.isspace()))


def ids(s, spaces=True):
    return np.array([ID[c] for c in tidy(s) if spaces or c != " "], np.int64)


def place(f):
    """(page, line on the page) from hand_3209_line_6.png."""
    m = re.match(r"(.*)_line_(\d+)", f)
    return (m[1], int(m[2])) if m else (f, 0)


def pages():
    """Every label of each page, also of lines whose picture is not here yet."""
    p = collections.defaultdict(dict)
    with open(f"{DATA}/{SPLIT}_labels.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            g, i = place(r["image_filename"].split("/")[-1])
            p[g][i] = r["line_text"]
    return p


def rows(name):
    p = f"{OUT}/{name}"
    return [json.loads(x) for x in open(p)] if os.path.exists(p) else []


def score(ckpt, seconds):
    net, P, t0 = reader(ckpt), pages(), time.time()
    S = Strangers([ids(t, False) for p in P.values() for t in p.values()])
    done, n = {r["f"] for r in rows("scores.jsonl")}, 0
    os.makedirs(OUT, exist_ok=True)
    out, hold = open(f"{OUT}/scores.jsonl", "a"), []

    def flush():
        hold.sort(key=lambda t: t[1].shape[1])
        for i in range(0, len(hold), 8):
            part = hold[i : i + 8]
            for (r, x, tall), lp in zip(part, frames(net, [x for _, x, _ in part])):
                g, k = place(r["f"])
                seed = zlib.crc32(r["f"].encode())
                y = ids(r["t"], False)
                q = free(lp)
                o = dict(
                    f=r["f"],
                    k=r["k"],
                    who=r["w_id"],
                    w=x.shape[1],
                    tall=tall,
                    n=len(y),
                    t=tidy(r["t"]),
                    lost=len(re.sub(r"[\s\ufeff]", "", r["t"])) - len(y),
                    read="".join(CHARS[c - 1] for c in q),
                    own=fit(lp, y, S, 24, seed),
                    others={},
                )
                for j, t in P[g].items():
                    v = ids(t, False)
                    if j != k and not np.array_equal(v, y) and (z := fit(lp, v, S, 8, seed + j)):
                        if z["share"] > 0.85:
                            z["run"] = []  # no candidate: spare the disk
                        o["others"][j] = z
                out.write(json.dumps(o, ensure_ascii=False) + "\n")
        out.flush()
        hold.clear()

    for r, g in real.load(SPLIT):
        if r["f"] in done:
            continue
        b = real.ink_box(g)
        hold.append((r, (real.crop(g) * 255).astype(np.uint8), b[3] - b[1]))
        n += 1
        if len(hold) == 64:
            flush()
        if time.time() - t0 > seconds:
            break
    flush()
    print(n, "lines in", round(time.time() - t0), "s,", len(done) + n, "in all")


def bell(x, m, s):
    return -0.5 * ((x - m) / s) ** 2 - np.log(s)


class Judge:
    """What a right label costs in each writer's hand, learnt from the lines themselves.

    `good` is 1 - share: 0 for a stranger's label, 1 for a label read exactly. A right label lies about
    its writer's own level, a wrong one about 0 whoever wrote it. Nothing here says how low a level may be,
    so a hand the reader finds hard is only judged with less certainty, and doubt keeps the line.
    """

    PART, SKIP = (
        6.5,
        3,
    )  # evidence for a wrong stretch, and letters passed over, that drop a line: each costs about 1 good line in 20 and 1 in 100

    TALL = 10  # pixels of ink height: some pictures hold much blank paper and were shrunk by its height

    def __init__(self, R):
        self.R = [r for r in R if r["own"]]
        a = np.array([1 - r["own"]["share"] for r in self.R])
        s = np.array([self.near(r["own"]) for r in self.R])
        who = [self.hand(r) for r in self.R]
        names = {w: i for i, w in enumerate(sorted(set(who)))}
        ix = np.array([names[w] for w in who])
        g = np.maximum(a > 3 * s, 1e-6)
        self.odds = 0.1
        for _ in range(30):
            mean = (g * a).sum() / g.sum()
            n = np.bincount(ix, g)
            level = np.maximum(0.08, (np.bincount(ix, g * a) + 3 * mean) / (n + 3))
            self.sd = max(0.06, np.sqrt((g * (a - level[ix]) ** 2).sum() / g.sum()))
            g = 1 / (1 + np.exp(-self.better(a, s, level[ix]) - np.log(1 / self.odds - 1)))
            self.odds = float(np.clip((1 - g).mean(), 0.02, 0.4))
        self.mean, self.level = float(mean), {w: float(level[i]) for w, i in names.items()}

    @staticmethod
    def near(z):
        return max(0.03, z["spread"])

    @staticmethod
    def hand(r):  # an unnamed writer is known by the page only
        return r["who"] if r["who"].strip().lower() not in ("", "unknown") else "page " + place(r["f"])[0]

    def better(self, a, s, level):
        """How much likelier `a` is for this writer's right label than for a stranger's (log)."""
        return bell(np.minimum(a, level), level, np.sqrt(self.sd**2 + s**2)) - bell(np.maximum(a, 0), 0, s)

    def value(self, r, z):
        return float(self.better(1 - z["share"], self.near(z), self.level.get(self.hand(r), self.mean)))

    def part(self, r, z):
        """Evidence that one stretch is a stranger's while the rest is this writer's (log)."""
        if len(z["run"]) < 3:
            return 0.0
        v = np.array(z["run"])
        m = (np.median(v[:, 0]) * len(v) + 3 * (1 - self.level.get(self.hand(r), self.mean))) / (len(v) + 3)
        m = float(np.clip(m, 0.02, 0.95))
        s = np.maximum(v[:, 1], 0.1)
        return float((bell(np.minimum(v[:, 0], 1), 1, s) - bell(np.maximum(v[:, 0], m), m, 0.02 + 0.3 * m**0.5)).max())

    def page(self, rs):
        """Each picture its label: the best whole arrangement of one page, no label used twice."""
        names = sorted({int(j) for r in rs for j in r["others"]} | {place(r["f"])[1] for r in rs})
        at = {j: i for i, j in enumerate(names)}
        V = np.full((len(rs), len(names) + len(rs)), -1e3)
        V[:, len(names) :] = 0  # the spare columns: no label at all
        stay, move = np.log(1 / self.odds - 1), np.log(self.odds / max(1, len(names) - 1))
        for i, r in enumerate(rs):
            if r["own"]:
                V[i, at[place(r["f"])[1]]] = self.value(r, r["own"]) + stay
            for j, z in r["others"].items():
                V[i, at[int(j)]] = self.value(r, z) + move
        for r, i, j in zip(rs, *linear_sum_assignment(-V)):
            own = place(r["f"])[1]
            j = names[j] if j < len(names) and V[i, j] > -900 else None
            o = dict(f=r["f"], k=r["k"], who=r["who"], page=place(r["f"])[0], sure=round(float(V[i].max()), 2))
            z = r["own"] if j == own else r["others"].get(str(j)) if j is not None else None
            o["part"] = round(self.part(r, z), 2) if z else 0
            if not r["own"]:
                o.update(verdict="drop", why="does not fit")
            elif r["tall"] < self.TALL:
                o.update(verdict="drop", why="too small to see")
            elif r["lost"] > 0.1 * r["n"]:
                o.update(verdict="drop", why="signs outside the vocabulary")
            elif j is None:
                o.update(verdict="drop", why="another text")
            elif z["skip"] >= self.SKIP:
                o.update(verdict="drop", why="words missing from the label")
            elif o["part"] > self.PART:
                o.update(verdict="drop", why="wrong in one place")
            elif j == own:
                o.update(verdict="keep", why="")
            elif V[i, at[j]] < 3:
                o.update(verdict="drop", why="another text, perhaps line %d" % j)
            else:
                o.update(verdict="repair", why="line %d" % j, use=j)
            yield o


def sort():
    R = rows("scores.jsonl")
    J, P = Judge(R), collections.defaultdict(list)
    for r in R:
        P[place(r["f"])[0]].append(r)
    V = [o for rs in P.values() for o in J.page(rs)]
    with open(OUT + "/verdict.jsonl", "w") as f:
        f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in V)
    c = collections.Counter((o["verdict"], re.sub(r"line \d+", "line N", o["why"])) for o in V)
    print(len(V), "lines,", len(J.level), "hands; wrong labels in 100:", round(100 * J.odds, 1))
    [print(f"  {n:6} {a} {b}") for (a, b), n in sorted(c.items())]
    return V, J


def held():
    """The writers no training file may hold: one in twelve, chosen by name, so a later run chooses the same."""
    who = {Judge.hand(o) for o in rows("verdict.jsonl")}
    return {w for w in who if zlib.crc32(("held " + w).encode()) % 12 == 0}


if __name__ == "__main__":
    if sys.argv[1] == "sort":
        sort()
    if sys.argv[1] == "score":
        score(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1e9)
