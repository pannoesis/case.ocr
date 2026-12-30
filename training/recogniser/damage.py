"""Everything that happens between a pen or a printer and the recogniser."""

import cv2
import numpy as np


def noise(rng, H, W, cell):
    a = rng.normal(0, 1, (max(2, int(H / cell) + 2), max(2, int(W / cell) + 2))).astype(np.float32)
    return cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC)


def bend(a, r, rng, hard=False):
    """Rotation, a page's curl near the spine, a camera's perspective: one resampling."""
    H, W = a.shape[:2]
    X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    ang = np.tan(np.radians(r.gauss(0, 0.55) if r.random() < 0.8 else r.uniform(-2, 2)))
    dy = (X - W / 2) * ang
    if r.random() < 0.25:
        dy += r.uniform(1, 6) * np.sin(X / W * np.pi * r.uniform(0.6, 2.4) + r.uniform(0, 6))
    sc = 1 + (X / W - 0.5) * (r.uniform(-0.16, 0.16) if r.random() < 0.25 else 0)
    lim = 20
    if hard:  # a sheet that was rolled, folded or photographed at an angle
        lim, x = 40, X[0]
        if r.random() < 0.6:
            dy = dy + (x - W / 2) * np.tan(np.radians(r.uniform(-4, 4)))
        if r.random() < 0.5:
            dy = dy + r.uniform(8, 40) * np.sin(x / W * np.pi * r.uniform(0.8, 3) + r.uniform(0, 6))
        for _ in range(r.choice([0, 1, 1, 2])):
            dy = dy + np.where(x > r.uniform(0, W), 1, 0) * (x - r.uniform(0, W)) * np.tan(
                np.radians(r.uniform(-1.5, 1.5))
            )
        if r.random() < 0.4:
            sc = 1 + (X / W - 0.5) * r.uniform(-0.5, 0.5)
        dy = dy - np.mean(dy)
        dy = dy * min(1, lim / max(1e-6, np.abs(dy).max()))
    dy = np.clip(dy, -lim, lim)
    # 32-bit on purpose: OpenCV 5 writes garbage at the edges from a 64-bit map.
    return cv2.remap(a, X, ((Y - H * 0.55) * sc + H * 0.55 + dy).astype(np.float32), cv2.INTER_LINEAR)


def paper(H, W, r, rng, base):
    k = min(1, (base - 60) / 180)
    p = np.full((H, W), base, np.float32)
    if r.random() < 0.6:
        p += noise(rng, H, W, r.uniform(40, 400)) * k * r.uniform(1, 12)
    if r.random() < 0.4:
        p += noise(rng, H, W, r.uniform(1.5, 6)) * k * r.uniform(1, 7)
    if r.random() < 0.15:
        p += (
            cv2.blur(rng.normal(0, 1, (H, W)).astype(np.float32), (r.choice([1, 15, 31]), r.choice([1, 3])))
            * k
            * r.uniform(4, 16)
        )
    if r.random() < 0.1:  # the fine wave pattern of licences and cheques
        X, Y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
        g = np.zeros((H, W), np.float32)
        for _ in range(r.randint(1, 3)):
            f, A, s = r.uniform(0.02, 0.09), r.uniform(4, 22), r.uniform(5, 16)
            g = np.maximum(
                g,
                (np.abs((Y + A * np.sin(X * f + r.uniform(0, 6))) % s - s / 2) < r.uniform(0.4, 1)).astype(np.float32),
            )
        p -= cv2.GaussianBlur(g, (0, 0), 0.6) * k * r.uniform(12, 60)
    if r.random() < 0.05:  # a photograph or tint behind the words
        p -= np.abs(noise(rng, H, W, r.uniform(15, 80))) * k * r.uniform(10, 45)
    return p


def rules(p, box, r):
    """Writing lines, dotted lines, table and character boxes around the words."""
    H, W = p.shape
    x0, y0, x1, y1 = box
    h, k = y1 - y0, r.random()
    tone, t = r.uniform(25, 170), r.choice([1, 1, 2, 2, 3])
    L = np.zeros((H, W), np.uint8)
    y = int(y1 + r.gauss(-0.06, 0.12) * h)
    if k < 0.4:
        cv2.line(L, (0, y), (W, y + r.randint(-3, 3)), 255, t, cv2.LINE_AA)
        if r.random() < 0.5:
            g = int(h * r.uniform(1.35, 2.1))
            cv2.line(L, (0, y - g), (W, y - g), 255, t, cv2.LINE_AA)
    elif k < 0.65:
        s = r.randint(5, 14)
        for x in range(r.randint(0, s), W, s):
            cv2.circle(L, (x, y), t, 255, -1, cv2.LINE_AA)
    elif k < 0.88:
        a, b = int(y0 - h * r.uniform(0.05, 0.5)), int(y1 + h * r.uniform(0.05, 0.45))
        cv2.line(L, (0, a), (W, a), 255, t)
        cv2.line(L, (0, b), (W, b), 255, t)
        for x in {int(x0 - h * r.uniform(0.12, 0.6)), int(x1 + h * r.uniform(0.12, 0.6))}:
            cv2.line(L, (x, a), (x, b), 255, t)
    else:
        for i in range(0, H, r.randint(14, 40)):
            cv2.line(L, (0, i), (W, i), 255, 1)
        for i in range(0, W, r.randint(14, 40)):
            cv2.line(L, (i, 0), (i, H), 255, 1)
        tone *= 0.45
    return p - L.astype(np.float32) / 255 * tone


def stamp(p, box, r, rng):
    """A round or square office stamp, a signature or a pen mark crossing the words."""
    H, W = p.shape
    s = np.zeros((H, W), np.uint8)
    h = box[3] - box[1]
    c = (r.randint(0, W), int(box[1] + h * r.uniform(-0.6, 1.6)))
    k = r.random()
    if k < 0.5:
        R = int(h * r.uniform(1.2, 3.2))
        t = r.randint(1, 4)
        cv2.circle(s, c, R, 255, t, cv2.LINE_AA)
        cv2.circle(s, c, int(R * 0.72), 255, max(1, t - 1), cv2.LINE_AA)
        for a in np.arange(0, 6.28, 0.23):
            q = (int(c[0] + R * 0.86 * np.cos(a)), int(c[1] + R * 0.86 * np.sin(a)))
            cv2.ellipse(
                s,
                q,
                (max(1, int(R * 0.06)), max(1, int(R * 0.1))),
                np.degrees(a) + 90,
                0,
                r.randint(120, 360),
                255,
                1,
                cv2.LINE_AA,
            )
    elif k < 0.65:
        w = int(h * r.uniform(2, 5))
        cv2.rectangle(s, (c[0], c[1] - h), (c[0] + w, c[1] + h // 3), 255, r.randint(1, 4), cv2.LINE_AA)
    else:
        n = r.randint(5, 16)
        t = np.cumsum(rng.normal(0, h * 0.45, (n, 2)), 0) + c
        t = np.stack([np.interp(np.linspace(0, n - 1, n * 8), np.arange(n), t[:, i]) for i in (0, 1)], 1)
        t = cv2.blur(t.astype(np.float32), (1, 9))
        cv2.polylines(s, [t.astype(np.int32)], False, 255, r.randint(1, 3), cv2.LINE_AA)
    a = s.astype(np.float32) / 255 * np.clip(0.7 + noise(rng, H, W, 9) * 0.35, 0.1, 1)
    return p * (1 - a * r.uniform(0.1, 0.45))


def ink(a, r, rng, hand):
    """Pressure, a dry pen, a starved printer, spread on wet paper."""
    H, W = a.shape
    k = r.random()
    if k < 0.13:
        a = cv2.dilate(a, np.ones((r.choice([2, 3]),) * 2, np.uint8))
    elif k < 0.24:
        a = cv2.erode(a, np.ones((2, r.choice([1, 2, 3])), np.uint8))
    if r.random() < (0.55 if hand else 0.25):
        a = a * np.clip(1 + noise(rng, H, W, r.uniform(8, 60)) * r.uniform(0.08, 0.32), 0.3, 1)
    if r.random() < 0.14:
        a = a * (noise(rng, H, W, r.uniform(1.2, 4)) > r.uniform(-1.9, -0.9))
    if r.random() < 0.07:
        a = a * (1 - 0.85 * (cv2.blur(rng.normal(0, 1, (H, 1)).astype(np.float32), (1, 3)) > r.uniform(0.9, 1.4)))
    if r.random() < 0.05:
        a = np.clip(cv2.GaussianBlur(a, (0, 0), 2) * 1.8, 0, 1)
    return a


def scan(g, r, rng, h):
    """An office scan of good paper: white, sharp, evenly lit. Most real pages are this, and nothing worse."""
    s = min(1.0, max(r.choice([1, 0.85, 0.7, 0.55, 0.45, 0.36]) * r.uniform(0.92, 1.08), 12 / h))
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if r.random() < 0.4:
        g = cv2.GaussianBlur(g, (0, 0), min(r.uniform(0.3, 0.9), h * s * 0.03))
    if r.random() < 0.3:
        g = g + rng.normal(0, r.uniform(1, 5), g.shape).astype(np.float32)
    g = np.clip(g, 0, 255).astype(np.uint8)
    if r.random() < 0.4:
        g = cv2.imdecode(cv2.imencode(".jpg", g, [1, r.randint(45, 92)])[1], 0)
    return g, s


def sensor(g, r, rng, h, contrast):
    """Scanner, fax, photocopier or phone, on a 0..255 grey page.

    h: letter height in pixels, contrast: paper minus ink. Damage is held to what a
    person could still read; a label nobody can see in the picture teaches guessing.
    """
    H, W = g.shape
    if r.random() < 0.22:  # a shadow or a lamp
        X = np.linspace(0, 1, W, dtype=np.float32)[None]
        Y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
        g = g * (
            1
            - r.uniform(0.1, 0.55)
            * 1
            / (1 + np.exp(-(X * r.uniform(-1, 1) + Y * r.uniform(-0.4, 0.4) + r.uniform(-0.5, 0.5)) * r.uniform(4, 40)))
        )
    if r.random() < 0.06:  # a fold
        x = r.randint(0, W - 1)
        d = np.abs(np.arange(W) - x)
        g = g + (np.exp(-d / r.uniform(1, 5)) * r.uniform(-70, 60)).astype(np.float32)[None]
    # The page's own resolution: a letter 9 to 60 pixels high.
    s = r.choice([1, 1, 0.75, 0.6, 0.5, 0.42, 0.34, 0.27, 0.22]) * r.uniform(0.9, 1.1)
    s = max(s, 11 / h)
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=r.choice([cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR]))
    else:
        s = 1.0
    k = r.random()
    if k < 0.3:
        g = cv2.GaussianBlur(g, (0, 0), min(r.uniform(0.3, 2), h * s * 0.05))
    elif k < 0.38:
        n = 5 if h * s > 34 else 3
        m = np.zeros((n, n), np.float32)
        m[n // 2] = 1 / n
        g = cv2.filter2D(g, -1, m if r.random() < 0.6 else m.T)
    if r.random() < 0.5:
        g = g + rng.normal(
            0, min(r.choice([2, 4, 8, 14, 22]), contrast * (0.13 if h * s < 20 else 0.2)), g.shape
        ).astype(np.float32)
    if r.random() < 0.06:
        m = rng.random(g.shape)
        q = r.uniform(0.002, 0.03)
        g = np.where(m < q, 0, np.where(m > 1 - q, 255, g)).astype(np.float32)
    if r.random() < 0.35:
        g = (np.clip(g, 0, 255) / 255) ** r.uniform(0.55, 1.8) * 255
    if r.random() < 0.3:
        lo, hi = r.uniform(0, 60), r.uniform(195, 255)
        g = lo + np.clip(g, 0, 255) * (hi - lo) / 255
    g = np.clip(g, 0, 255).astype(np.uint8)
    k = r.random()
    if k < 0.1:  # black and white scan or photocopy
        t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_OTSU)
        g = np.where(g > t + r.uniform(-14, 14), 255, 0).astype(np.uint8)
    elif k < 0.15:
        n = max(9, int(g.shape[0] * r.uniform(0.2, 0.6)) | 1)
        g = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, n, r.uniform(5, 16))
    elif k < 0.17:
        b = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) * 16 + 8
        g = np.where(
            g > np.tile(b, (g.shape[0] // 4 + 1, g.shape[1] // 4 + 1))[: g.shape[0], : g.shape[1]], 255, 0
        ).astype(np.uint8)
    if r.random() < 0.35:
        g = cv2.imdecode(cv2.imencode(".jpg", g, [1, r.randint(12, 80)])[1], 0)
    if r.random() < 0.04:
        g = 255 - g
    return g, s
