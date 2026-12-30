"""A letter model in the engine's own table (indra_ocr/lm.py): interpolated Kneser-Ney with three discounts.

python -m training.language.lm_make OUT.npz ORDER MIN_COUNT NAME[:TIMES] ...     reads TEXT/corpus_NAME.txt
"""

import re, sys, numpy as np
from training.language.texts import L
from training.recogniser.gen import META
from training.recogniser.model import vocab

VOCAB, BITS = 2936, 12


def stream(names, order, ids, f):
    a = []
    for n in names:
        n, k = (n.split(":") + ["1"])[:2]
        for s in list(open(f"{L}/corpus_{n}.txt", encoding="utf-8")) * int(k):
            a += [0] * (order - 1) + [ids[c] for c in f(s.rstrip("\n")) if c in ids]
    return np.array(a, np.uint64)


def grams(x, n):
    """Every run of n tokens that ends in a letter, packed; the line start (0) only ever pads."""
    k = np.zeros(len(x), np.uint64)
    for i in range(n):
        k[n - 1 :] |= x[i : len(x) - (n - 1 - i)] << np.uint64(BITS * (n - 1 - i))
    k = k[n - 1 :]
    return k[x[n - 1 :] > 0]


def discounts(c):
    n = [max(1, int((c == i).sum())) for i in range(1, 5)]
    y = n[0] / (n[0] + 2 * n[1])
    return np.clip(
        [0] + [i - (i + 1) * y * n[i] / n[i - 1] for i in (1, 2, 3)], [0, 0.1, 0.2, 0.3], [0, 0.95, 1.9, 2.9]
    )


def build(x, order, least=1):
    b = np.uint64(BITS)
    keys, counts = [None] * order, [None] * order
    keys[-1], counts[-1] = np.unique(grams(x, order), return_counts=True)
    for n in range(order - 2, -1, -1):  # below the top, a gram counts once for each letter seen before it
        keys[n], counts[n] = np.unique(keys[n + 1] & np.uint64((1 << BITS * (n + 1)) - 1), return_counts=True)
    out, prev = {"order": order, "vocab_size": VOCAB, "bits": BITS}, None
    for n in range(order):
        k, c = keys[n], counts[n]
        D = discounts(c)
        h, at, tot = np.unique(k >> b, return_inverse=True, return_counts=True)
        N = np.bincount(at, c)
        keep = np.ones(len(k), bool) if n < order - 1 else c >= least
        own = np.where(keep, (c - D[np.minimum(c, 3)]) / N[at], 0)
        left = 1 - np.bincount(at, own)  # what the unseen share
        low = 1 / VOCAB if n == 0 else prev[1][np.searchsorted(prev[0], k & np.uint64((1 << BITS * n) - 1))]
        p = own + left[at] * low
        prev = (k, p)
        live = np.bincount(at, keep) > 0
        out[f"k{n}"], out[f"v{n}"] = k[keep], np.log(p[keep]).astype(np.float32)
        out[f"hk{n}"], out[f"hb{n}"] = h[live], np.log(np.maximum(left[live], 1e-9)).astype(np.float32)
    return out


SIGN, NUM = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz", "".join(map(chr, range(0x1369, 0x137D)))
FLAT = -4.0  # alpha * FLAT + beta = 0: the model neither wants the sign nor minds it
WORD = (
    -5.0
)  # the least at the start of a word, where a sign after ordinary words keeps its learned number but is never ruled out


def fair(m, w, ids):
    """No view on which sign stands in a code, an amount or a number: a wrong one there looks as good as the right one.

    Every Latin letter and digit gets the same number, and so does every Ge'ez numeral, whatever stands before. It is FLAT
    after another such sign, also with a space or a dash between, and there the stops, dashes and spaces are FLAT too.
    Only a word already in small Latin letters is helped (w, learned with the letters as they are).
    m is learned with all of SIGN written 0 and all of NUM written as the first numeral."""
    b, one = np.uint64(BITS), np.uint64((1 << BITS) - 1)
    at = lambda k, i: (k >> np.uint64(BITS * i)) & one
    of = lambda x: np.array([ids[c] for c in x if c in ids], np.uint64)
    S, N, small = of(SIGN), of(NUM), of(SIGN[36:])
    E = np.sort(np.concatenate([S, N]))
    big = np.concatenate([S[:36], N])
    gap = of([c for c in ids if not c.isalpha() and c not in SIGN + NUM])
    start = np.append(gap, np.uint64(0))
    pairs = lambda h, t: ((h[:, None] << b) | t[None]).ravel()
    flat = lambda k: (k, np.full(len(k), FLAT, np.float32))

    def spread(k, v, i, z, to):
        f = at(k, i) == z
        base = k[f] - (z << np.uint64(BITS * i))
        return np.concatenate([k[~f]] + [base + (t << np.uint64(BITS * i)) for t in to]), np.concatenate(
            [v[~f]] + [v[f]] * len(to)
        )

    def share(k, v, z, to):
        return spread(k, v - np.log(len(to)).astype(np.float32) * (at(k, 0) == z), 0, z, to)

    out = {n: m[n] for n in ("order", "vocab_size", "bits")}
    for n in range(m["order"]):
        for a, v, first in (("hk", "hb", 0), ("k", "v", 1)):  # first: where the history starts in the key
            k, x = m[f"{a}{n}"], m[f"{v}{n}"]
            end = n + first
            sign = lambda i: (at(k, i) == S[0]) | (at(k, i) == N[0])
            few = (
                sum((sign(i).astype(int) for i in range(first, end)), np.zeros(len(k), int)) <= 1
            )  # one sign in a history,
            if n > 1:
                few &= ~sign(first)  # none at its end: the shorter one does
            if n > 2:
                few &= ~(np.isin(at(k, first), gap) & sign(first + 1))  # nor one and a space
            if n > 2 and a == "k":
                few &= ~sign(0)  # (to keep the file small)
            k, x = k[few], x[few]
            if a == "k":
                k, x = share(*share(k, x, S[0], S), N[0], N)
            for i in range(first, end):
                k, x = spread(*spread(k, x, i, S[0], S), i, N[0], N)
            add = []
            if n:  # after a small letter: the model of words
                g = ~np.isin(at(k, first), small)
                k, x = k[g], x[g]
                k2, x2 = w[f"{a}{n}"], w[f"{v}{n}"]
                f = np.isin(at(k2, first), small)
                for i in range(first, end):
                    f &= ~np.isin(at(k2, i), S[:10]) & ~np.isin(at(k2, i), N)
                k2, x2 = k2[f], x2[f]
                add.append(share(*share(k2, x2, S[0], S[:10]), N[0], N) if a == "k" else (k2, x2))
            if a == "k":  # at the start of a word it is not less than WORD
                h = out[f"hk{n}"]
                last = at(h, 0)
                h = h[last == 0] if n > 2 else h[np.isin(last, start)]
                q = pairs(h, E)
                f = np.isin(k, q)
                old = np.full(len(q), -99, np.float32)
                i = np.searchsorted(q, k[f])
                old[i] = x[f]
                assert (q[i] == k[f]).all()
                v_ = np.maximum(old, np.float32(WORD))
                if n == 2:
                    v_[np.isin(at(q, 2), big) & np.isin(at(q, 1), gap)] = FLAT  # after a sign and a space or a dash
                k, x = k[~f], x[~f]
                add.append((q, v_))
            if n == 1 and a == "k":  # after a sign
                f = ~(np.isin(at(k, 1), big) & (np.isin(at(k, 0), E) | np.isin(at(k, 0), gap)))
                k, x = k[f], x[f]
                add.append(flat(pairs(big, np.concatenate([E, gap]))))
            if n == 2:  # and after a digit and one small letter
                h = pairs(S[:10], small)
                add.append(flat(pairs(h, S)) if a == "k" else (h, np.zeros(len(h), np.float32)))
            k, x = np.concatenate([k] + [q[0] for q in add]), np.concatenate([x] + [q[1] for q in add])
            o = np.argsort(k)
            assert (np.diff(k[o]) > 0).all(), (a, n)
            out[f"{a}{n}"], out[f"{v}{n}"] = k[o], x[o]
    return out


if __name__ == "__main__":
    ids = {c: i + 2 for i, c in enumerate(vocab(META)) if len(c) == 1}  # the reader's class + 1, as the engine packs it
    order, least = int(sys.argv[2]), int(sys.argv[3])
    x = stream(sys.argv[4:], order, ids, lambda s: re.sub(f"[{NUM}]", NUM[0], re.sub("[0-9A-Za-z]", "0", s)))
    w = stream(
        sys.argv[4:],
        order,
        ids,
        lambda s: re.sub(f"[{NUM}]", NUM[0], re.sub("[0-9]", "0", s)) if re.search("[a-z]", s) else "",
    )
    m = fair(build(x, order, least), build(w, order, least), ids)
    np.savez_compressed(sys.argv[1], **m)
    print(
        sys.argv[1],
        int((x > 0).sum()),
        "letters;",
        [len(m[f"k{n}"]) for n in range(order)],
        "entries;",
        [len(m[f"hk{n}"]) for n in range(order)],
        "histories",
    )
