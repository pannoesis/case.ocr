"""From a photo or a scan to the flat, level, clean page Indra can read, and the way back to the picture it came from.

flat() finds the sheet and undoes the slant of the camera; white() makes paper white and ink dark. Both leave a
page alone that does not need them. Every step keeps the 3x3 matrix, so a box can be drawn on the first picture.
"""

import cv2
import numpy as np

cv2.setNumThreads(2)
LONG = 3400  # pixels: a text line of an A4 page is then about 45 high, and Indra reads it at 32
THUMB = 640


def order(q):
    """Corners from the top left, clockwise."""
    q = np.float32(q)
    c = q - q.mean(0)
    q = q[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), 0)


def quads(small):
    """Sheets of paper in a small grey picture, by brightness at a few limits: (score, corners)."""
    h, w = small.shape
    b = cv2.GaussianBlur(small, (0, 0), 3)
    out = []
    otsu = cv2.threshold(b, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    for t in {int(np.clip(otsu + d, 5, 250)) for d in (-25, -12, 0, 12, 25)}:
        m = (b > t).astype(np.uint8)
        k = np.ones((9, 9), np.uint8)
        m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            if cv2.contourArea(c) < 0.2 * h * w:
                continue
            hull = cv2.convexHull(c)
            per = cv2.arcLength(hull, True)
            for e in (0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08):
                q = cv2.approxPolyDP(hull, e * per, True)
                if len(q) <= 4:
                    break
            if len(q) != 4:
                continue
            q = order(q[:, 0])
            a = cv2.contourArea(q)
            fill = cv2.contourArea(c) / max(a, 1)
            if not 0.9 < fill < 1.08:
                continue
            v = np.roll(q, -1, 0) - q
            n = np.linalg.norm(v, axis=1)
            cos = [abs(float(np.dot(v[i], v[i - 1]) / (n[i] * n[i - 1] + 1e-6))) for i in range(4)]
            if max(cos) > 0.5 or min(n) < 0.2 * min(h, w):
                continue  # a corner under 60 degrees is not a sheet seen by a person
            out.append((edge(b, q), q))
    return sorted(out, key=lambda s: -s[0])


def edge(b, q):
    """How much darker it gets just outside the sheet, on its weakest side that lies inside the picture."""
    h, w = b.shape
    c = q.mean(0)
    s = []
    for i in range(4):
        p = q[i] + (q[(i + 1) % 4] - q[i]) * np.linspace(0.08, 0.92, 40)[:, None]
        d = q[(i + 1) % 4] - q[i]
        n = np.float32([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-6)
        if np.dot(n, p.mean(0) - c) < 0:
            n = -n
        o = p + n * 7
        i_ = p - n * 7
        ok = (o[:, 0] >= 0) & (o[:, 0] < w) & (o[:, 1] >= 0) & (o[:, 1] < h)
        if ok.mean() < 0.5:
            continue  # the sheet runs out of the picture here
        g = lambda z: b[np.clip(z[ok][:, 1], 0, h - 1).astype(int), np.clip(z[ok][:, 0], 0, w - 1).astype(int)].astype(
            float
        )
        s.append(float(np.median(g(i_) - g(o))))
    return min(s) if len(s) >= 2 else 0.0


def shrink(g, long=LONG):
    s = min(1.0, long / max(g.shape))
    return (cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s) if s < 1 else (g, 1.0)


def flat(g, keep=None):
    """The sheet alone, seen from straight above: (page, matrix from the picture to the page, what was done).
    keep: boxes that must stay on the sheet (text already found); a cut that loses a tenth of them is refused."""
    s = THUMB / max(g.shape)
    small = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    for score, q in quads(small):
        if score < 12:
            break
        q = q / s
        h, w = g.shape
        if cv2.contourArea(np.float32(q)) > 0.97 * h * w:
            break  # the sheet is the whole picture
        if keep is not None and len(keep):
            c = np.float32([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2] for b in keep])
            inside = np.mean([cv2.pointPolygonTest(np.float32(q), (float(x), float(y)), False) >= 0 for x, y in c])
            if inside < 0.9:
                continue
        n = lambda a, b: float(np.linalg.norm(q[a] - q[b]))
        W, H = max(n(0, 1), n(3, 2)), max(n(0, 3), n(1, 2))
        m = 0.012 * max(W, H)  # a little of the desk, so no edge letter is cut
        M = cv2.getPerspectiveTransform(np.float32(q), np.float32([[m, m], [W + m, m], [W + m, H + m], [m, H + m]]))
        return (
            cv2.warpPerspective(
                g,
                M,
                (int(W + 2 * m), int(H + 2 * m)),
                flags=cv2.INTER_AREA if W * H < h * w else cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            ),
            M,
            True,
        )
    return g, np.eye(3), False


def specks(g):
    """Share of pixels that stand alone, far from all their neighbours: grain of a bad scan or a dark photo."""
    return float((cv2.absdiff(g, cv2.medianBlur(g, 3)) > 30).mean())


def white(g, grain=True):
    """Paper white, ink dark, shadows gone, grain gone: (page, what was done)."""
    did = []
    if grain and specks(g) > 0.02:
        g = cv2.medianBlur(g, 3)
        did.append("grain removed")
    k = 960 / max(g.shape)
    s = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else g
    bg = cv2.medianBlur(cv2.dilate(cv2.GaussianBlur(s, (3, 3), 0), np.ones((13, 13), np.uint8)), 41)
    p = float(np.median(bg))
    lo, hi = np.percentile(bg, (3, 97))
    d = 1 - s.astype(np.float32) / np.maximum(bg, 1)
    ink = float(np.percentile(d[d > 0.12], 80)) if (d > 0.12).mean() > 0.001 else 0.0
    if p > 235 and hi - lo < 25 and ink > 0.55:
        return g, did  # a clean scan stays as it is
    if ink == 0:
        return g, did  # nothing written
    bg = cv2.resize(bg, g.shape[::-1], interpolation=cv2.INTER_LINEAR).astype(np.float32)
    d = 1 - g / np.maximum(bg, 1)
    did.append("shadows and contrast")
    q = d[::7, ::7]
    m = float(np.median(q))
    lo = min(
        max(0.04, m + 3 * float(np.median(np.abs(q - m)))), ink * 0.45
    )  # the pattern of the paper itself stays white
    return np.clip(255 * (1 - np.clip((d - lo) / max(ink * 0.95 - lo, 0.08), 0, 1) * 0.92), 0, 255).astype(
        np.uint8
    ), did


def dots(g):
    """A fax or a 1-bit scan draws grey as black and white dots. Seen from a little further away they are grey again, and letters stand out.
    Told by two things: hardly any grey, and ink that changes at every other pixel. Clean 1-bit text changes only at its edges."""
    if ((g > 40) & (g < 215)).mean() > 0.25:
        return g
    b = g < 128
    n = float((b[:, 1:] != b[:, :-1]).mean() + (b[1:] != b[:-1]).mean()) / 2
    return cv2.GaussianBlur(g, (0, 0), 1.1) if n > 0.18 else g
