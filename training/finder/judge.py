"""How well boxes hold the lines of a page: characters covered, lines missed, cut, joined, and boxes on nothing. Numpy alone."""

import numpy as np

SEEN, N = 0.3, 24  # a line less visible than this is asked of nobody
VERDICTS = ["whole", "cut", "joined", "clipped", "two rows", "missed"]


def judge(L, B, marks=()):
    """L: lines with bent edges, B: boxes in the same pixels -> dict of counts. Adds l['cover'], l['verdict'] to every line."""
    L = [l for l in L if len(l["top"]) > 1]
    B = np.float32(B).reshape(-1, 4 if not len(B) else len(B[0]))[:, :4]
    n = len(L)
    out = dict(lines=0, chars=0, covered=0.0, boxes=len(B), false=0, doubled=0, unseen=0, **{v: 0 for v in VERDICTS})
    X, T, F = np.zeros((n, N)), np.zeros((n, N)), np.zeros((n, N))
    for i, l in enumerate(L):
        a, b = max(l["top"][0][0], l["bot"][0][0]), min(l["top"][-1][0], l["bot"][-1][0])
        a, b = (a, b) if b > a else (l["top"][0][0], l["top"][-1][0] + 1)
        X[i] = a + (b - a) * (np.arange(N) + 0.5) / N
        T[i], F[i] = np.interp(X[i], *np.float64(l["top"]).T), np.interp(X[i], *np.float64(l["bot"]).T)
    h = np.maximum(1, np.median(F - T, 1)) if n else np.zeros(0)
    tall = h + (np.ptp((T + F) / 2, 1) if n else 0)
    if n and len(B):
        x = (X[:, None] >= B[None, :, None, 0]) & (X[:, None] <= B[None, :, None, 2])
        v = np.minimum(F[:, None], B[None, :, None, 3]) - np.maximum(T[:, None], B[None, :, None, 1])
        on = x & (v > 0.5 * (F - T)[:, None])
        touch = (x & (v > 0.2 * (F - T)[:, None])).any(2)
        on &= ((B[:, 3] - B[:, 1])[None] <= 2.4 * tall[:, None])[..., None]  # a box over half the page finds nothing
        W = on.mean(2)  # line x box: share of the line it holds
    else:
        on, W, touch = np.zeros((n, len(B), N), bool), np.zeros((n, len(B))), np.zeros((n, len(B)), bool)
    x0, x1 = X[:, 0], X[:, -1]
    for i, l in enumerate(L):
        big = np.flatnonzero(W[i] > 0.1)
        two = set()
        for j in big:
            for k in np.flatnonzero(W[:, j] > 0.3):
                if (
                    k != i
                    and min(x1[i], x1[k]) - max(x0[i], x0[k]) > 0.3 * min(x1[i] - x0[i], x1[k] - x0[k])
                    and 0.4 < h[k] / h[i] < 2.5
                    and abs(
                        np.interp(np.clip((x0[i] + x1[i]) / 2, x0[k], x1[k]), X[k], (T[k] + F[k]) / 2)
                        - np.interp(np.clip((x0[k] + x1[k]) / 2, x0[i], x1[i]), X[i], (T[i] + F[i]) / 2)
                    )
                    > 0.5 * min(h[i], h[k])
                ):
                    two.add(j)
        good = [j for j in range(len(B)) if j not in two]
        c = float(on[i][good].any(0).mean()) if good else 0.0
        far = any(
            k != i
            and W[k, j] > 0.3
            and max(x0[k] - x1[i], x0[i] - x1[k]) > 2.5 * h[i]
            and not any(
                max(x0[q], min(x1[i], x1[k])) < min(x1[q], max(x0[i], x0[k])) and W[q, j] > 0.3
                for q in range(n)
                if q not in (i, k)
            )
            for j in big
            if j not in two
            for k in np.flatnonzero(W[:, j] > 0.3)
        )
        l["cover"] = c
        l["verdict"] = (
            "two rows"
            if two and c < 0.5
            else "missed"
            if c < 0.5
            else "clipped"
            if c < 0.85
            else "cut"
            if sum(j not in two for j in big) > 1
            else "joined"
            if far
            else "whole"
        )
        if l.get("seen", 1) <= SEEN:
            out["unseen"] += 1
            continue
        m = l.get("n", 1)
        out["lines"] += 1
        out["chars"] += m
        out["covered"] += m * c
        out[l["verdict"]] += 1
    M = [np.float32(m["quad"]) for m in marks]
    M = [(*m.min(0) - 6, *m.max(0) + 6) for m in M]
    for j, b in enumerate(B):
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        out["false"] += not (touch[:, j].any() or any(m[0] < cx < m[2] and m[1] < cy < m[3] for m in M))
        if j:
            i = np.clip(np.minimum(b[2], B[:j, 2]) - np.maximum(b[0], B[:j, 0]), 0, None) * np.clip(
                np.minimum(b[3], B[:j, 3]) - np.maximum(b[1], B[:j, 1]), 0, None
            )
            a = (B[:j, 2] - B[:j, 0]) * (B[:j, 3] - B[:j, 1])
            out["doubled"] += bool((i > 0.5 * np.minimum(a, (b[2] - b[0]) * (b[3] - b[1]))).any())
    return out


def add(a, b):
    return {k: a.get(k, 0) + v for k, v in b.items()}


def row(name, o, ms=None):
    n, c, p = max(1, o["lines"]), max(1, o["chars"]), max(1, o.get("pages", 1))
    return (
        f"{name:26}{o['lines']:6}{100 * o['covered'] / c:9.2f}"
        + "".join(f"{100 * o[v] / n:8.2f}" for v in ("missed", "cut", "joined", "two rows", "clipped"))
        + f"{o['false'] / p:8.2f}{o['doubled'] / p:8.2f}"
        + (f"{ms:8.0f}" if ms is not None else "")
    )


HEAD = f"{'':26}{'lines':>6}{'chars %':>9}" + "".join(
    f"{v:>8}" for v in ("missed%", "cut%", "joined%", "2 rows%", "clipped%", "false/p", "double/p")
)
