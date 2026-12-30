"""What copiers, printers and years do to a page. Each works on a grey picture, its bare paper, and the words' height h and box.

copier(...)  half-printed words, bands without toner, streaks, dirt, a copy of a copy, ghosts, slipping paper
old(...)     scratches, rubbed and faded ink, stains, foxing, worn creases, tape, small holes and tears, show-through
"""

import cv2, numpy as np
from training.recogniser.damage import noise


def step(v):
    return 1 / (1 + np.exp(-np.clip(v, -40, 40)))


def soft(a, w):
    return cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(0.4, w))


def lines(shape, r, n, h, steep, long):
    """Thin scratches or hairs: a mask."""
    H, W = shape
    m = np.zeros(shape, np.uint8)
    for _ in range(n):
        x, y, a, l = (
            r.uniform(0, W),
            r.uniform(0, H),
            np.radians(r.gauss(90 if steep else 0, 18)),
            h * r.uniform(0.6, long),
        )
        b = r.gauss(0, 0.15) * l
        q = np.array(
            [[x, y], [x + np.cos(a) * l / 2 + b, y + np.sin(a) * l / 2], [x + np.cos(a) * l, y + np.sin(a) * l]]
        )
        t = np.linspace(0, 1, 14)[:, None]
        cv2.polylines(
            m,
            [np.round((1 - t) ** 2 * q[0] + 2 * t * (1 - t) * q[1] + t * t * q[2]).astype(np.int32)],
            False,
            255,
            r.choice([1, 1, 1, 2, 2, 3]),
            cv2.LINE_AA,
        )
    return m.astype(np.float32) / 255


def copier(g, bg, box, r, rng, k):
    H, W = g.shape
    x0, y0, x1, y1 = box
    h = y1 - y0
    d = np.clip(bg - g, 0, None)
    A = np.ones((H, W), np.float32)
    dirt = np.zeros((H, W), np.float32)
    X, Y = np.arange(W, dtype=np.float32)[None], np.arange(H, dtype=np.float32)[:, None]
    for f in r.sample(["half", "bands", "patch", "streaks", "dirt", "again", "ghost", "slip"], r.choice([1, 2, 2, 3])):
        if f == "half":  # the top or the foot of the words did not take
            c = y0 + h * r.uniform(0.12, 0.2 + 0.18 * k)
            c = c if r.random() < 0.5 else y0 + y1 - c
            s = 1 if c < (y0 + y1) / 2 else -1
            wave = cv2.resize(rng.normal(0, 0.05 * h, (1, 6)).astype(np.float32), (W, 1), interpolation=cv2.INTER_CUBIC)
            a = step(s * (Y - c - wave) / (h * r.uniform(0.02, 0.1)))
            if r.random() < 0.5:
                p = r.uniform(x0, x1)
                a = np.maximum(a, step(r.choice([-1, 1]) * (X - p) / h * 3))  # only along part of the line
            A *= r.uniform(0, 0.25) + (1 - r.uniform(0, 0.05)) * a * 0.95
        if f == "bands":  # white bars where the drum had no toner
            across = r.random() < 0.6
            for _ in range(r.randint(1, 5)):
                n = W if across else H
                c, w = r.uniform(0, n), h * r.uniform(0.03, 0.1 + 0.14 * k)
                A *= 1 - r.uniform(0.6, 1) * np.exp(-((((X if across else Y) - c) / w) ** 4))
        if f == "patch":
            A *= np.clip(r.uniform(0.75, 1.05) + noise(rng, H, W, h * r.uniform(0.5, 4)) * (0.15 + 0.3 * k), 0.12, 1)
        if f == "streaks":
            for _ in range(r.randint(1, 6)):
                dirt = np.maximum(
                    dirt,
                    np.exp(-(((X - r.uniform(0, W)) / r.uniform(0.6, 2.5)) ** 2))
                    * r.uniform(30, 150)
                    * np.ones_like(Y),
                )
        if f == "dirt":
            m = np.zeros((H, W), np.uint8)
            for _ in range(int(W * H / h**2 * r.uniform(0.3, 2 + 5 * k))):
                cv2.circle(m, (r.randrange(W), r.randrange(H)), max(0, int(abs(r.gauss(0, h * 0.025)))), 255, -1)
            dirt = np.maximum(dirt, m * r.uniform(0.4, 0.8))
        if f == "again":  # a copy of a copy: greys vanish, edges swell or starve
            for _ in range(r.choice([1, 2, 2, 3])):
                d = np.clip(
                    (soft(d, h * r.uniform(0.008, 0.022)) / max(1, np.percentile(d, 99.7)) - r.uniform(0.2, 0.42))
                    * r.uniform(2, 5)
                    + 0.5 * r.uniform(-0.3, 0.3),
                    0,
                    1,
                ) * r.uniform(150, 215) + rng.normal(0, 3, (H, W)).astype(np.float32)
                d = np.clip(d, 0, None)
        if f == "ghost":
            d = np.maximum(
                d,
                np.roll(d, (int(h * r.uniform(-0.12, 0.12)), int(h * r.uniform(0.06, 0.3))), (0, 1))
                * r.uniform(0.15, 0.4),
            )
        if f == "slip":  # the sheet moved while it was scanned
            c, w = int(r.uniform(x0, x1)), int(h * r.uniform(0.1, 0.5))
            s = r.uniform(-0.12, 0.12) * h
            q = np.interp(np.arange(W), [c, c + w], [0, s]).astype(np.float32)
            xx, yy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
            d = cv2.remap(d.astype(np.float32), xx, yy + q[None], cv2.INTER_LINEAR)
    return np.clip(bg - np.maximum(d * A, dirt), 0, 255)


def old(g, bg, box, r, rng, k):
    H, W = g.shape
    x0, y0, x1, y1 = box
    h = y1 - y0
    d = np.clip(bg - g, 0, None)
    p = bg.copy()
    A = np.ones((H, W), np.float32)
    X, Y = np.arange(W, dtype=np.float32)[None], np.arange(H, dtype=np.float32)[:, None]
    for f in r.sample(
        ["scratch", "fade", "rub", "stain", "fox", "crease", "tape", "holes", "through", "yellow"],
        r.choice([2, 2, 3, 4]),
    ):
        if f == "scratch":  # the ink scraped off, or dark marks on top
            m = lines((H, W), r, r.randint(2, 6 + int(14 * k)), h, r.random() < 0.5, 6)
            if r.random() < 0.6:
                A *= 1 - m * r.uniform(0.6, 1)
                p = np.maximum(p, p + m * r.uniform(0, 25))
            else:
                p = p - m * r.uniform(30, 120)
        if f == "fade":
            A *= r.uniform(0.35 if k > 0.5 else 0.5, 0.8)
        if f == "rub":
            c, w = r.uniform(x0, x1), h * r.uniform(1, 5)
            A *= 1 - r.uniform(0.4, 0.5 + 0.3 * k) * np.exp(
                -(((X - c) / w) ** 2) - ((Y - r.uniform(y0, y1)) / (h * r.uniform(0.3, 1))) ** 2
            )
        if f == "stain":  # water or tea: a tint with a darker rim
            c, R = (r.uniform(0, W), r.uniform(-0.5, 1.5) * H), h * r.uniform(1.5, 6)
            q = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2) + noise(rng, H, W, h * 1.2) * h * 0.3
            p = (
                p
                - r.uniform(8, 45) * step((R - q) / (h * 0.05))
                - r.uniform(10, 60) * np.exp(-(((q - R) / (h * r.uniform(0.04, 0.12))) ** 2))
            )
        if f == "fox":
            p = p - (noise(rng, H, W, h * r.uniform(0.15, 0.5)) > r.uniform(1.6, 2.4)) * r.uniform(15, 60)
        if f == "crease":  # a worn fold: the ink is gone along it
            for _ in range(r.choice([1, 1, 2])):
                if r.random() < 0.75:
                    q = np.abs(X - r.uniform(0, W) - noise(rng, H, W, h)[:, :1] * h * 0.03) * np.ones_like(Y)
                else:
                    q = np.abs(Y - r.uniform(y0 - 0.1 * h, y1 + 0.1 * h) - (X - W / 2) * r.uniform(-0.01, 0.01))
                w = h * r.uniform(0.02, 0.06 + 0.06 * k)
                A *= 1 - r.uniform(0.6, 1) * np.exp(-((q / w) ** 2))
                p = p + np.exp(-((q / w) ** 2)) * r.uniform(-50, 30)
        if f == "tape":
            a = r.uniform(-0.2, 1) * W
            b = a + h * r.uniform(2, 9)
            m = ((X > a) & (X < b)) * np.ones_like(Y)
            p = p - m * r.uniform(8, 40)
            p = p - np.exp(-((np.minimum(abs(X - a), abs(X - b)) / 1.5) ** 2)) * r.uniform(15, 60)
        if f == "holes":  # moth, staple, a nick: smaller than a letter, so the rest still tells it
            m = np.zeros((H, W), np.uint8)
            for _ in range(r.randint(1, 4)):
                cv2.ellipse(
                    m,
                    (r.randrange(W), r.randrange(H)),
                    (max(1, int(h * r.uniform(0.03, 0.14))), max(1, int(h * r.uniform(0.03, 0.14)))),
                    r.uniform(0, 180),
                    0,
                    360,
                    255,
                    -1,
                )
            m = m.astype(np.float32) / 255
            A *= 1 - m
            p = p * (1 - m) + m * r.choice([255, 30, 120])
        if f == "through":
            p = p - soft(np.roll(d[:, ::-1], int(h * r.uniform(-0.6, 0.6)), 0), h * 0.03) * r.uniform(0.08, 0.28)
        if f == "yellow":
            p = p * r.uniform(0.6, 0.9) + noise(rng, H, W, h * 3) * r.uniform(2, 14)
    return np.clip(p - d * A * np.clip(p / np.maximum(bg, 1), 0.3, 1.1), 0, 255)
