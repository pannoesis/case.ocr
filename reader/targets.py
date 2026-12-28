"""What the finder has to answer for a page, exactly as det_post.decode takes it apart, and the way back to boxes.

  encode(lines, marks, scale, hw, valid)  -> core, dist (top, foot), weight, picture, picture weight: at half the input's size
  strips(out, ...)                        -> lines as decode finds them, but bent ones keep their bends: boxes, and the edges of each

For a level line the core, the distances and so the decoded box are those of Indra's own encode_targets, to the number. For a bent one the
core and both distances follow the paper: the core stays one piece and clear of its neighbours, where a level band across the whole box would
cut into the lines above and below. decode then gives the box of the line's middle height; strips gives the box that holds all of it.
"""

import math

import numpy as np

from indra_ocr.det_post import CORE_FRAC, CORE_X_SHRINK, OUT_STRIDE as S  # numpy alone; the trainer's Python has no cv2

SEEN, ONE, TWO = 0.3, 1.0, 2.5  # a line less visible than this teaches nothing; Indra's label rule in line heights


def group(L):
    """Pieces of one row as Indra's labels join them. Returns the joined lines and the gaps nobody is taught about: (piece, piece)."""
    out, doubt = [], []
    if not L:
        return out, doubt
    h_ = np.array([np.median(l["bot"][:, 1] - l["top"][:, 1]) for l in L])
    m0, m1 = (np.array([(l["top"][e, 1] + l["bot"][e, 1]) / 2 for l in L]) for e in (0, -1))
    x0, x1 = (np.array([l["top"][e, 0] for l in L]) for e in (0, -1))
    I = np.argsort(x0, kind="stable").tolist()
    nxt, used = {}, np.zeros(len(L), bool)
    for a in I:  # the nearest piece to the right on the same height
        g, h = x0 - x1[a], np.maximum(h_, h_[a])
        ok = (
            (g > -0.5 * h) & (g < TWO * h) & (np.abs(m1[a] - m0) < 0.4 * h) & (np.minimum(h_, h_[a]) > 0.45 * h) & ~used
        )
        ok[a] = False
        if not ok.any():
            continue
        b = int(np.argmin(np.where(ok, g, 1e9)))
        g, h = g[b], h[b]
        if (
            g < ONE * h
            and not (L[a].get("cell") and L[b].get("cell"))
            and (L[a]["seen"] > SEEN) == (L[b]["seen"] > SEEN)
        ):
            nxt[a] = b
            used[b] = True
        else:
            doubt.append((L[a], L[b]))
    for i in I:
        if used[i]:
            continue
        c = [L[i]]
        while i in nxt:
            i = nxt[i]
            c.append(L[i])
        out.append(
            c[0]
            if len(c) == 1
            else {
                **c[0],
                "top": np.concatenate([l["top"] for l in c]),
                "bot": np.concatenate([l["bot"] for l in c]),
                "n": sum(l["n"] for l in c),
                "seen": min(l["seen"] for l in c),
            }
        )
    return out, doubt


def edges(l, s, dx=0.0, dy=0.0):
    t, b = l["top"] * s - (dx, dy), l["bot"] * s - (dx, dy)
    return t[np.argsort(t[:, 0], kind="stable")], b[np.argsort(b[:, 0], kind="stable")]


def encode(L, marks, s, hw, valid, at=(0, 0), joined=False):
    """L in page pixels; the page is scaled by s and cut from (x, y) = at. hw: the input, a multiple of 32; valid: how much of it is page."""
    h, w = hw[0] // S, hw[1] // S
    core, dist, weight = np.zeros((h, w), np.float32), np.zeros((2, h, w), np.float32), np.zeros((h, w), np.float32)
    pic, pw = np.zeros((h, w), np.float32), np.ones((h, w), np.float32)
    weight[: math.ceil(valid[0] / S), : math.ceil(valid[1] / S)] = 1
    pw *= weight
    L, doubt = (L, []) if joined else group(L)
    Y = (np.arange(h, dtype=np.float32) + 0.5) * S
    for m in marks:  # ink that is no line: a stamp or a signature may be found or not, a photograph is a picture
        q = np.float32(m["quad"]) * s - at
        x0, y0, x1, y1 = (int(v // S) for v in (*q.min(0), *(q.max(0) + S)))
        z = np.s_[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]
        if m["kind"] == "photo":
            pic[z] = 1
        else:
            weight[z] = 0
            pw[z] = 0 if m["kind"] == "emblem" else pw[z]

    def band(l, frac, shrink):
        t, b = edges(l, s, *at)
        x0, x1 = (t[0, 0] + b[0, 0]) / 2, (t[-1, 0] + b[-1, 0]) / 2
        lh = float(np.median(np.interp(t[:, 0], b[:, 0], b[:, 1]) - t[:, 1]))
        if lh < 2 or x1 - x0 < 2:
            return None
        sx = min(shrink * lh, 0.25 * (x1 - x0))
        c0 = int(math.floor((x0 + sx) / S))
        c1 = max(c0 + 1, int(math.ceil((x1 - sx) / S)))
        c0, c1 = max(0, c0), min(w, c1)
        if c1 <= c0:
            return None
        X = (np.arange(c0, c1) + 0.5) * S
        u, v = np.interp(X, t[:, 0], t[:, 1]), np.interp(X, b[:, 0], b[:, 1])
        c, f = (u + v) / 2, frac / 2 * (v - u)
        r0 = np.maximum(0, np.floor((c - f) / S)).astype(int)
        r1 = np.minimum(h, np.maximum(r0 + 1, np.ceil((c + f) / S))).astype(int)
        a, z = r0.min(), r1.max()
        if z <= a:
            return None
        R = np.arange(a, z)[:, None]
        return (
            np.s_[a:z, c0:c1],
            (R >= r0) & (R < r1),
            (Y[a:z, None] - u[None]).astype(np.float32),
            (v[None] - Y[a:z, None]).astype(np.float32),
            lh,
            v.max(),
            u.min(),
        )

    for a, b in doubt:  # one line or two: either answer is right
        g = dict(top=np.float32([a["top"][-1], b["top"][0]]), bot=np.float32([a["bot"][-1], b["bot"][0]]))
        g["top"][0, 0] -= 0.3 * (a["bot"][0, 1] - a["top"][0, 1])
        g["top"][1, 0] += 0.3 * (a["bot"][0, 1] - a["top"][0, 1])
        g["bot"][:, 0] = g["top"][:, 0]
        q = band(g, 1.2, 0.0)
        if q:
            weight[q[0]][q[1]] = 0
    for l in sorted(
        L, key=lambda l: -float(np.median(l["bot"][:, 1] - l["top"][:, 1]))
    ):  # larger lines first, so a small line drawn later keeps its own band
        q = band(l, CORE_FRAC, CORE_X_SHRINK)
        if q is None:
            continue
        z, m, u, v, lh, foot, head = q
        o = band(l, 1.3, 0.0)
        if (
            l["seen"] <= SEEN or head < -0.4 * lh or foot > hw[0] + 0.4 * lh
        ):  # nobody can see it, or the cut runs through it
            if o:
                weight[o[0]][o[1] & (core[o[0]] == 0)] = 0
            continue
        core[z][m] = 1
        dist[0][z][m], dist[1][z][m] = u[m], v[m]
        weight[z][m] = np.maximum(weight[z][m], min(3.0, max(1.0, (14 / lh))))  # small lines count for more
    return core, dist, weight, pic, pw


def pieces(m):
    """Connected pieces (up, down, left, right): their picture and x, y, w, h, area of each. The trainer's Python has scipy, the engine's cv2."""
    try:
        import cv2
    except ImportError:
        from scipy import ndimage

        lab, n = ndimage.label(m)
        a = np.bincount(lab.ravel(), minlength=n + 1)
        return lab, [
            (z[1].start, z[0].start, z[1].stop - z[1].start, z[0].stop - z[0].start, int(a[i]))
            for i, z in enumerate(ndimage.find_objects(lab), 1)
        ]
    _, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=4)
    return lab, st[1:].tolist()


def strips(out, thresh=0.5, min_area=2, bent=0.12):
    """[N, 5] boxes in input pixels, as det_post.decode has them, but holding all of a bent line; and for each its edges [n, 3]: x, top, foot."""
    p = 1 / (1 + np.exp(-out[0]))
    lab, st = pieces(p > thresh)
    B, E = [], []
    for i, (x, y, w, h, area) in enumerate(st, 1):
        if area < min_area:
            continue
        z = np.s_[y : y + h, x : x + w]
        m = lab[z] == i
        Y = ((np.arange(y, y + h) + 0.5) * S)[:, None]
        c = np.maximum(m.sum(0), 1)
        T, F = ((Y - out[1][z]) * m).sum(0) / c, ((Y + out[2][z]) * m).sum(0) / c
        k = m.sum()
        y0, y1 = float(((Y - out[1][z]) * m).sum() / k), float(((Y + out[2][z]) * m).sum() / k)
        lh = max(1.0, y1 - y0)
        ex = CORE_X_SHRINK * lh
        X = (np.arange(x, x + w) + 0.5) * S
        a, b = x * S - ex, (x + w) * S + ex
        if w > 4:  # the edges as smooth curves, carried on to both ends
            d = max(2, int(lh / S / 2))
            f = lambda v: np.convolve(np.pad(v, d, "edge"), np.ones(2 * d + 1) / (2 * d + 1), "valid")
            T, F = f(T), f(F)
            j = min(w - 1, max(3, int(1.5 * lh / S)))
            C = (T + F) / 2
            if np.ptp(C) > bent * lh:  # level lines keep decode's own box
                q = (F - T).mean() / 2
                ends = [C[0] - (C[j] - C[0]) / j * ex / S, C[-1] + (C[-1] - C[-1 - j]) / j * ex / S]
                y0, y1 = min(C.min(), *ends) - q, max(C.max(), *ends) + q
        B.append((a, y0, b, y1, float(p[z][m].mean())))
        E.append(np.stack([np.r_[a, X, b], np.r_[T[0], T, T[-1]], np.r_[F[0], F, F[-1]]], 1).astype(np.float32))
    return np.float32(B).reshape(-1, 5), E
