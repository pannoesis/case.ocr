"""A sheet whose lines bow and climb, made level once, before anything is cut out of it.

A page of a stapled bundle lifts at the corner: its lines dip and climb by one or two line heights. An upright box round such a line
holds its neighbour as well, and no reader can tell the two apart. The line finder has followed the line all along: targets.strips gives the
upper and the lower edge of every line. Here one smooth field of up-and-down moves is fitted to all of them, so that every line comes out
level, and the page is redrawn by it. Lines that are level already leave the page as it is, to the byte.

  up = bends(edges, shape)      a grid of moves, or None: nothing on this page bends enough to matter
  draw(up, g)                   the level page        at(up, points)   where points of the bent page lie on the level one
"""

import cv2
import numpy as np

BOW, LINES = 0.35, 3  # a page is touched when so many lines leave their own level by this much of their height
NX, NY, KEEP = 21, 25, 1.5  # nodes across and down; how stiff the field is where no line holds it


def bends(edges, shape):
    H, W = shape
    L = []
    for e in edges:
        h = float(np.median(e[:, 2] - e[:, 1]))
        n = e[-1, 0] - e[0, 0]
        if h > 4 and n > 3 * h:
            L.append((e[:, 0], (e[:, 1] + e[:, 2]) / 2, h))
    if len(L) < LINES:
        return None
    mid = float(np.median([h for *_, h in L]))
    L = [l for l in L if 0.5 * mid < l[2] < 2.5 * mid]
    if sum(np.ptp(c) > BOW * h for _, c, h in L) < LINES:
        return None
    R, C, V, Y, row = [], [], [], [], 0
    m = NX * NY
    for i, (x, c, h) in enumerate(L):  # move(x, c) + c = this line's level, whatever that is
        k = max(6, int((x[-1] - x[0]) / (W / NX / 2)))
        X = np.linspace(x[0], x[-1], k)
        c = np.interp(X, x, c)
        w = 1 / h
        for j, q in hat(X, c, H, W):
            R.append(np.arange(k) + row)
            C.append(j)
            V.append(q * w)
        R.append(np.arange(k) + row)
        C.append(np.full(k, m + i))
        V.append(np.full(k, -w))
        Y.append(-c * w)
        row += k
    A = np.zeros((row + NX * NY * 2 + 2 + len(L), m + len(L)), np.float64)
    np.add.at(A, (np.concatenate(R), np.concatenate(C)), np.concatenate(V))
    b = np.zeros(len(A))
    b[:row] = np.concatenate(Y)
    N = np.arange(m).reshape(NY, NX)
    q = KEEP / mid * 0.1
    r = row  # bends little between the lines, and least of all up and down
    for a in (N, N.T):
        t = np.stack([a[:, :-2].ravel(), a[:, 1:-1].ravel(), a[:, 2:].ravel()], 1)
        k = np.arange(len(t)) + r
        A[k, t[:, 0]] = q
        A[k, t[:, 1]] = -2 * q
        A[k, t[:, 2]] = q
        r += len(t)
    A[r, :m] = 1e-3 / mid
    r += 1  # on the whole the page stays where it is
    for i, (x, c, h) in enumerate(L):
        A[r + i, m + i] = 0.02 / mid
        b[r + i] = 0.02 / mid * c.mean()  # and every line near its own height
    G = A.T @ A
    G[np.diag_indices(len(G))] += 1e-9
    up = np.linalg.solve(G, A.T @ b)[:m].reshape(NY, NX).astype(np.float32)
    # Rows may stretch but never fold, and the lines must come out better than they went in.
    if np.diff(up, axis=0).min() < -0.6 * H / (NY - 1) or np.median(
        [np.ptp(c + move(up, x, c, H, W)) / h for x, c, h in L]
    ) > np.median([np.ptp(c) / h for _, c, h in L]):
        return None
    return up


def hat(x, y, H, W):
    """The four nodes about each point, and how much each counts."""
    u, v = np.clip(x / W * (NX - 1), 0, NX - 1.001), np.clip(y / H * (NY - 1), 0, NY - 1.001)
    i, j = u.astype(int), v.astype(int)
    f, g = u - i, v - j
    return [
        (j * NX + i, (1 - f) * (1 - g)),
        (j * NX + i + 1, f * (1 - g)),
        ((j + 1) * NX + i, (1 - f) * g),
        ((j + 1) * NX + i + 1, f * g),
    ]


def move(up, x, y, H, W):
    return sum(up.ravel()[j] * q for j, q in hat(np.asarray(x, float), np.asarray(y, float), H, W))


def draw(up, g):
    if up is None:
        return g
    H, W = g.shape[:2]
    X = np.arange(W)
    Y = np.arange(H, dtype=np.float32)[:, None].repeat(9 * NX, 1)
    x = np.linspace(0, W - 1, 9 * NX)
    y = Y.copy()
    for _ in range(6):
        y = Y - move(up, np.broadcast_to(x, y.shape).ravel(), y.ravel(), H, W).reshape(
            y.shape
        )  # which row of the bent page lands here
    y = np.float32(y)
    i = np.interp(X, x, np.arange(len(x)))
    a = np.minimum(i.astype(int), len(x) - 2)
    f = np.float32(i - a)[None]
    return cv2.remap(
        g,
        np.float32(X)[None].repeat(H, 0),
        y[:, a] * (1 - f) + y[:, a + 1] * f,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def at(up, p, shape):
    if up is None:
        return p
    p = np.array(p, float)
    p[:, 1] += move(up, p[:, 0], p[:, 1], *shape)
    return p
