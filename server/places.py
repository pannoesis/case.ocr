"""Where each word of a run stands. The reader gives a place to a run; inside it the words are told apart by the bare paper between them."""

import cv2
import numpy as np

import say


def split(ink, n, want, h):
    """n words over the columns of a piece: the n-1 gaps that are widest and nearest to where they should be, in order."""
    W = len(ink)
    on = np.flatnonzero(ink)
    if not len(on):
        return None
    a, z = int(on[0]), int(on[-1]) + 1
    e = np.flatnonzero(np.diff(ink[a:z].astype(np.int8))) + a + 1
    G = [(int(e[i]), int(e[i + 1])) for i in range(0, len(e) - 1, 2)]
    G = [g for g in G if g[1] - g[0] >= max(2, 0.08 * h)]
    if len(G) < n - 1:
        return None
    s = z - a
    best = [(0.0, ())]
    cost = lambda g, w: abs((g[0] + g[1]) / 2 - (a + w * s)) / h - 1.6 * min(1.2, (g[1] - g[0]) / h)
    L = [[1e9] * (len(G) + 1) for _ in range(n)]
    B = [[0] * (len(G) + 1) for _ in range(n)]
    L[0] = [0.0] * (len(G) + 1)
    for k in range(1, n):
        for j in range(k, len(G) + 1):
            take = L[k - 1][j - 1] + cost(G[j - 1], want[k - 1])
            L[k][j], B[k][j] = (take, 1) if take < L[k][j - 1] else (L[k][j - 1], 0)
    cut, j = [], len(G)
    for k in range(n - 1, 0, -1):
        while not B[k][j]:
            j -= 1
        cut.append(G[j - 1])
        j -= 1
    cut.reverse()
    x = [a] + [v for g in cut for v in g] + [z]
    return [(x[2 * i], x[2 * i + 1]) for i in range(n)]


def unruled(d):
    """The ink of a piece without the line people write on: dots, dashes or a rule are thin and lie along one low row, also where nothing is written; writing that touches them stays."""
    h, w = d.shape
    up = np.zeros((h + 1, w), np.int32)
    dn = np.zeros((h + 1, w), np.int32)
    for y in range(h):
        up[y + 1] = (up[y] + 1) * d[y]
    for y in range(h - 1, -1, -1):
        dn[y] = (dn[y + 1] + 1) * d[y]
    thin = d & (up[1:] + dn[:-1] - 1 <= max(3, 0.13 * h))
    bare = ~(d & ~thin).any(0)
    e = np.flatnonzero(np.diff(np.r_[0, bare.astype(np.int8), 0]))
    wide = np.zeros(w, bool)
    for a, z in zip(e[::2], e[1::2]):
        wide[a:z] = z - a > 0.7 * h  # where nothing is written: a rule goes on there, the bar of a letter does not
    t = thin & wide
    t = t | np.roll(t, 1, 0) | np.roll(t, -1, 0)
    on = t.sum(1) > max(0.7 * h, 0.3 * wide.sum())
    on[: h // 2] = False
    return d & ~(thin & (np.convolve(on, np.ones(5), "same") > 0)[:, None])


def find(page, im):
    """Adds `at` to every run: [left, right] of each word, in the places of the page."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    for b in page["blocks"]:
        for r in say.runs(b):
            ws = [w[0] for w in r["words"]]
            x0, y0, x1, y1 = r["box"]
            n = len(ws)
            if not n:
                r["at"] = []
                continue
            at = say.shares(ws)
            got = None
            a, c, p, q = max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
            if n > 1 and p - a > 8 and q - c > 5:
                v = g[c:q, a:p]
                lim, _ = cv2.threshold(cv2.GaussianBlur(v, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                m = max(1, (q - c) // 10)
                dark = unruled(v < lim)[m:-m].sum(0) > max(1, 0.04 * (q - c))
                if dark.mean() < 0.9:
                    got = split(dark, n, [(at[i][1] + at[i + 1][0]) / 2 for i in range(n - 1)], q - c)
            r["at"] = [[round(a + u, 1), round(a + w, 1)] for u, w in got] if got else say.spread(r["box"], ws)
