"""Take the slope and the slow bend out of one line of writing before it is cut to the reader's height.

A sloping line needs a taller box, so its letters come out smaller at 32 px. This finds the smooth path the writing
follows, a + b*u + c*u^2 along the line, and moves every column up or down by it.

  patch, box = straight(gray, box)      a page (or a line picture) and the line's box -> what to give crop_line

The path is the one that makes the row profile sharpest: when all letters sit on one level, the ink piles up in few
rows. That looks at the whole line at once, so a tall letter, a stamp or a neighbour's tail does not pull it.
Only loops over small arrays, so it ports to Go as it is: closing, histogram, runs, bins, two small grid searches, one remap.
"""

import cv2
import numpy as np

from indra_ocr.rec_preproc import is_dark_line

ROWS = 40  # the line is measured at this height; finer finds no better path
BIN = 8  # columns that move together while measuring, more on a long line
GAIN = 1.05  # the profile must sharpen this much, or the line stays as it is
MOVE = 0.10  # and the path must cover this share of the line's height: less is not seen at 32 px
LONG = 3.5  # shorter lines (in their own heights) say too little about a slope
RULE = 0.7  # a lone rule: this much of its ink is level strokes
WOB, SOLID = (
    0.08,
    0.98,
)  # or dots and dashes: their middles keep this near one row, in their own height, and this much from top to bottom is ink


def closing(g, k):
    """The paper behind the ink: brightest within k, then darkest of those."""
    q = np.ones((k, k), np.uint8)
    return cv2.erode(cv2.dilate(g, q), q)


def runs(m, n):
    """The mask without level strokes of n pixels or more: ruled lines and box edges, never letters."""
    q = np.ones((1, n), np.uint8)
    return m & ~cv2.dilate(cv2.erode(m, q, borderValue=0), q, borderValue=0)


def ink(g):
    """Where there is ink, on a grey picture ROWS high or so."""
    g = cv2.blur(g, (3, 3))  # grain is not writing
    d = closing(g, max(3, len(g) // 2) | 1).astype(np.int16) - g
    top = np.cumsum(np.bincount(d.ravel().clip(0, 255), minlength=256))
    t = max(18.0, 0.4 * float(np.searchsorted(top, 0.995 * top[-1])))
    return (d > t).astype(np.uint8)


def score(P, C):
    """How sharp the row profile is when bin i moves up by C[k, i] rows, for every path k."""
    B, R = P.shape
    lo, pad = np.floor(C).astype(np.int32), int(np.abs(C).max()) + 2
    f, n = (C - lo)[:, :, None], R + 2 * pad
    at = (
        np.arange(len(C), dtype=np.int32)[:, None, None] * n + pad - lo[:, :, None] + np.arange(R, dtype=np.int32)
    )  # where each row lands
    h = np.bincount(at.ravel(), (P[None] * (1 - f)).ravel(), len(C) * n) + np.bincount(
        (at - 1).ravel(), (P[None] * f).ravel(), len(C) * n
    )
    return (h * h).reshape(len(C), n).sum(1)


def path(g):
    """(rows to move up, for each column of g; how much sharper the profile gets)"""
    H, W = g.shape
    s = min(1.0, ROWS / H)
    q = cv2.resize(g, (max(8, round(W * s)), max(4, round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else g
    R, C = q.shape
    m, n = runs(ink(q), int(1.2 * R)), max(BIN, C // 64)
    B = C // n
    P = m[:, : B * n].reshape(R, B, n).sum(2).T.astype(np.float64)
    if (P.sum(1) > 2).sum() < 5:
        return np.zeros(W), 1.0
    P /= np.maximum(1, P.sum(1, keepdims=True)) ** 0.5  # a black blot counts for little more than a letter
    u = (np.arange(B) + 0.5) * n / C * 2 - 1
    v = u * u - 1 / 3
    best, a, b, top = 0.0, 0.0, 0.0, R / 2
    base = score(P, np.zeros((1, B)))[0]
    # The first, wide search takes bins two by two: half the work, and the finer ones mend it.
    k = B // 2 if B >= 24 else 0
    P2, u2, v2 = (
        (P[: 2 * k].reshape(k, 2, R).sum(1), u[: 2 * k].reshape(k, 2).mean(1), v[: 2 * k].reshape(k, 2).mean(1))
        if k
        else (P, u, v)
    )
    for n, (step, ra, rb) in enumerate(((2.0, top, top / 2), (1.0, 2, 2), (0.5, 1, 1), (0.25, 0.5, 0.5))):
        i, j = (
            t.ravel()
            for t in np.meshgrid(
                a + np.arange(-ra, ra + 0.01, step), b + np.arange(-rb, rb + 0.01, step), indexing="ij"
            )
        )
        s_ = score(P, np.outer(i, u) + np.outer(j, v)) if n else score(P2, np.outer(i, u2) + np.outer(j, v2))
        s_ *= 1 - 0.002 * (np.abs(i) + np.abs(j))  # of two equals, the flatter
        k = int(s_.argmax())
        best, a, b = s_[k], i[k], j[k]
    x = (np.arange(W) + 0.5) / W * 2 - 1
    return (a * x + b * (x * x - 1 / 3)) / s, float(best / max(base, 1e-9))


def lone_rule(m):
    """Whether the levelled ink is a printed rule, whole, dashed or dotted, and no writing. Blown up to the reader's height
    a rule reads as a long run of made-up letters."""
    m = m[:, m.any(0)]
    if not m.size:
        return False
    R = len(m)
    a, b = m.argmax(0), R - m[::-1].argmax(0)  # where each column's ink begins and ends
    # Dots and dashes are solid; Ethiopic numerals keep to one row as well, between their two bars, but are hollow.
    p = m.sum(1)
    y = np.nonzero(p > 0.04 * p.max())[0]  # small writing may stand in a much taller box
    if ((a + b) / 2).std() < WOB * (y[-1] - y[0] + 1) and m.sum() > SOLID * (b - a).sum():
        return True
    rest = runs(m, int(1.5 * R) + 2)
    if rest.sum() > (1 - RULE) * m.sum():
        return False
    # A word before a long rule, as on a form, is writing: it stands tall, and the rule is thin beside it.
    return bool(np.median(b - a) >= 0.3 * R or (rest.sum(0) > 0.5 * R).sum() < 0.3 * R)


def band(g, h):
    """The rows the line's ink fills, looking out from where most of it is until the ink ends, never more than h; and whether it is but a rule."""
    s = min(1.0, ROWS / h)
    q = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
    m = ink(q)
    p = runs(m, int(1.2 * h * s)).sum(1).astype(float)
    p = np.maximum(0, p - np.sort(p)[len(p) // 10])  # what is on every row is dirt
    n = max(3, int(0.4 * h * s))
    v = np.convolve(p, np.ones(n), "valid")
    v[
        np.abs(np.arange(len(v)) + n / 2 - len(p) / 2) > 0.25 * h * s
    ] = -1  # the line lies about the middle of its box; a neighbour does not
    a = int(v.argmax())
    b = a + n - 1
    low = 0.04 * p.max()
    while a > 0 and p[a - 1] > low and b - a < h * s:
        a -= 1
    while b < len(p) - 1 and p[b + 1] > low and b - a < h * s:
        b += 1
    a, b = a / s, (b + 1) / s
    rule = lone_rule(m[int(round(a * s)) : int(round(b * s))])
    if rule and s < 1:  # small writing in a tall box is a row of blots at this size: look closer
        s = min(1.0, 3 * ROWS / h)
        q = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g
        rule = lone_rule(ink(q)[int(a * s) : int(np.ceil(b * s))])
    return a, b, rule


def straight(gray, box, dark=None):
    """The line's own piece of the page with its writing level, and its box there. Untouched when it is level already, or a rule with no writing."""
    x0, y0, x1, y1 = (float(v) for v in box[:4])
    h, (H, W) = y1 - y0, gray.shape
    if x1 - x0 < LONG * h or h < 8:
        return gray, box
    X0, X1 = max(0, int(x0 - 0.1 * h)), min(W, int(np.ceil(x1 + 0.1 * h)))
    Y0, Y1 = max(0, int(y0 - 0.1 * h)), min(H, int(np.ceil(y1 + 0.1 * h)))
    g = gray[Y0:Y1, X0:X1]
    if dark is None:
        dark = is_dark_line(gray, box)
    c, gain = path(255 - g if dark else g)
    if gain < GAIN or np.ptp(c) < MOVE * h:
        return gray, box
    # Room all round for the path and for crop_line's margin; beyond the page there is paper, not the edge row drawn on.
    k = int(np.ceil(np.abs(c).max() + 0.4 * h)) + 2
    n = X1 - X0
    full = np.concatenate([np.full(int(0.4 * h), c[0]), c, np.full(int(0.4 * h), c[-1])])
    x = np.arange(len(full), dtype=np.float32) + X0 - int(0.4 * h)
    X, Y = np.meshgrid(x, np.arange(Y0 - k, Y1 + k, dtype=np.float32))
    out = cv2.remap(
        gray,
        X,
        (Y + full[None].astype(np.float32)),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=float(np.median(g)),
    )
    p = out[:, int(0.4 * h) : int(0.4 * h) + n]
    a, b, rule = band((255 - p if dark else p)[k - 2 : k + 2 + Y1 - Y0], h)
    if rule:
        return gray, box
    a, b = a + k - 2, b + k - 2
    return out, (x0 - X0 + int(0.4 * h), a, x1 - X0 + int(0.4 * h), b)


def ink_box(g):
    """The words' box on a line image: what the page detector would return. Its sizes are for a line 64 px high."""
    if g.shape[0] > 80:
        k = 64 / g.shape[0]
        return tuple(int(round(v / k)) for v in ink_box(cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)))
    bg = cv2.medianBlur(cv2.resize(g, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 15)
    d = cv2.resize(bg, g.shape[::-1]).astype(np.float32) - g
    t = max(18.0, float(np.percentile(d, 99.5)) * 0.4)
    m = (d > t).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    H, W = g.shape
    keep = [s for s in st[1:n] if s[4] >= 5 and not (s[2] > 0.5 * W and s[3] < 0.2 * H)]  # not specks, not ruled lines
    if not keep:
        return 0, 0, W, H
    k = np.array(keep)
    area = k[:, 4].astype(float)
    y0, y1 = k[:, 1], k[:, 1] + k[:, 3]
    big = area >= np.median(area) * 0.5
    lo, hi = np.percentile(y0[big], 6), np.percentile(y1[big], 94)
    return int(k[:, 0].min()), int(lo), int((k[:, 0] + k[:, 2]).max()), int(max(hi, lo + 8))
