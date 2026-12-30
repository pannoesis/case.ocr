"""What happens to a whole sheet between the desk and the finder, with every line's place followed through it.

  harm(sheet, r, rng, kinds, k) -> (grey picture, lines, marks). kinds: any of KINDS; k: 0 mild .. 1 severe
  sample(maker, kept, r, rng)   -> the same for training: a sheet and a mixture of damage
  python -m training.finder.harm show OUT.png [KIND...]     one sheet under each damage, with its lines drawn

A line is two bent edges (top, bot: points from left to right), so tilt, curl and folds bend the truth as they bend the ink. `seen`
is how well the line's own ink still shows where the truth says it is: it also proves that the truth went where the ink went.
"""

import random
import sys

import cv2
import numpy as np

from training.finder.sheets import K, Kept, Maker, TRAIN
from training.recogniser.damage import ink, noise, paper, sensor, stamp
from training.recogniser.twist import bare
from training.recogniser.wear import copier, old

cv2.setNumThreads(1)
BEND = "tilt curl fold camera crumple".split()
KINDS = BEND + "shadow copy specks halftone stains through faint stamps".split()


# ---- bends: one map from the bent page back to the flat one, and the way forward for the truth
def bend(H, W, r, rng, kinds, k):
    """(map x, map y, light, forward) for a page H x W; the measure of everything is the page's own width."""
    s = 8
    h, w = H // s + 2, W // s + 2
    x, y = np.meshgrid(np.arange(w, dtype=np.float32) * s, np.arange(h, dtype=np.float32) * s)
    X, Y, light = x.copy(), y.copy(), np.zeros((h, w), np.float32)
    A = np.eye(3)
    if "tilt" in kinds:
        A = np.vstack(
            [cv2.getRotationMatrix2D((W / 2, H / 2), r.uniform(0.4, 1.2 + 7 * k) * r.choice([-1, 1]), 1.0), [0, 0, 1]]
        )
    if "camera" in kinds:
        m = (0.02 + 0.07 * k) * W
        q = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        p = q + rng.uniform(-m, m, (4, 2)).astype(np.float32)
        A = cv2.getPerspectiveTransform(q, p) @ A
    if "curl" in kinds:  # a book's spine or a rolled sheet: rows rise and fall together
        a, c, b = (
            r.uniform(0.006, 0.012 + 0.03 * k) * W * r.choice([-1, 1]),
            r.uniform(-0.05, 1.05) * W,
            r.uniform(0.15, 0.5) * W,
        )
        f = (
            np.exp(-(((x - c) / b) ** 2))
            if r.random() < 0.6
            else 0.5 * np.sin(x / W * np.pi * r.uniform(0.8, 2.6) + r.uniform(0, 6))
        )
        Y = Y + a * f * (1 + 0.4 * (y / H - 0.5) * r.uniform(-1, 1))
        light += np.gradient(f, axis=1) * b / s * r.uniform(-60, 60) * (0.3 + k)
    if "fold" in kinds:
        for _ in range(r.choice([1, 2, 2, 3])):
            t = np.tan(np.radians(r.uniform(0.4, 1 + 2.2 * k) * r.choice([-1, 1])))
            if r.random() < 0.5:
                c = r.uniform(0.1, 0.9) * W
                Y = Y + np.where(x > c, (x - c) * t, 0)
                d = np.abs(x - c)
                side = x > c
            else:
                c = r.uniform(0.1, 0.9) * H
                X = X + np.where(y > c, (y - c) * t, 0)
                d = np.abs(y - c)
                side = y > c
            light += (
                np.exp(-d / r.uniform(3, 12)) * r.uniform(-90, 50) * (0.4 + 0.6 * k) + side * r.uniform(-25, 10) * k
            )
    if "crumple" in kinds:
        f = sum(noise(rng, h, w, W * c / s) * c for c in (0.05, 0.1, 0.2)) / 0.35
        a = r.uniform(0.002, 0.003 + 0.005 * k) * W
        Y = Y + f * a
        X = X + noise(rng, h, w, W * 0.12 / s) * a
        light += (np.gradient(f, axis=0) + np.gradient(f, axis=1)) * r.uniform(30, 90) * (0.4 + k)
    B = np.linalg.inv(A)
    q = np.stack([x.ravel(), y.ravel(), np.ones(x.size, np.float32)])
    q = B @ q
    q = (q[:2] / q[2]).reshape(2, h, w).astype(np.float32)  # bent page -> level page -> its own bends
    mx, my = (
        cv2.remap(m.astype(np.float32), q[0] / s, q[1] / s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        for m in (X - x, Y - y)
    )
    mx, my = mx + q[0], my + q[1]
    up = lambda m: cv2.warpAffine(
        m.astype(np.float32),
        np.float32([[1 / s, 0, 0], [0, 1 / s, 0]]),
        (W, H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    mx, my, light = map(up, (mx, my, light))

    def forward(p):
        """Where flat points went: the map turned round by following its own error."""
        p = np.float32(p)
        d = cv2.perspectiveTransform(p[None], A)[0]
        at = lambda m, d: cv2.remap(
            m,
            d[None, :, 0].astype(np.float32),
            d[None, :, 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )[0]
        L = B[:2, :2]
        G = np.linalg.inv(L)
        for _ in range(12):
            c = np.clip(d, 0, [W - 1, H - 1])
            e = np.stack([at(mx, c), at(my, c)], 1) + (d - c) @ L.T - p
            d = d - e @ G.T
        return d

    return mx, my, light, forward


def shadow(g, r, k):
    H, W = g.shape
    X = np.linspace(0, 1, W, dtype=np.float32)[None]
    Y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    m = np.ones((H, W), np.float32)
    for _ in range(r.choice([1, 1, 2])):
        m = m * (
            1
            - r.uniform(0.15, 0.35 + 0.4 * k)
            / (1 + np.exp(-(X * r.uniform(-1, 1) + Y * r.uniform(-1, 1) + r.uniform(-0.5, 0.5)) * r.uniform(4, 60)))
        )
    return g * m


def patches(g, lines, r, rng, k, f, n):
    """wear.py's damage on parts of the page, measured by a line that lies there."""
    H, W = g.shape
    for _ in range(n if lines else 0):
        l = r.choice(lines)
        x0, y0, x1, y1 = l["top"][0][0], l["top"][:, 1].min(), l["top"][-1][0], l["bot"][:, 1].max()
        h = float(np.clip(y1 - y0, 8, 70))
        m = h * r.uniform(1.5, 9)
        a, b = int(max(0, y0 - m)), int(min(H, y1 + m))
        c, d = (0, W) if r.random() < 0.6 else (int(max(0, x0 - 3 * h)), int(min(W, x1 + 3 * h)))
        if b - a < 24 or d - c < 40:
            continue
        q = g[a:b, c:d]
        g[a:b, c:d] = f(q, bare(q), (max(0, x0 - c), y0 - a, min(d, x1) - c, y1 - a), r, rng, k)
    return g


def screen(g, r, k):
    """Grey drawn as dots: a newspaper's round screen, a printer's ordered one, or a fax's scattered dots."""
    H, W = g.shape
    g = np.clip(g, 0, 255)
    v = r.random()
    if v < 0.45:
        c, a = r.uniform(2.6, 3.4 + 2.4 * k), np.radians(r.choice([0, 15, 45, 75]))
        Y, X = np.mgrid[:H, :W].astype(np.float32)
        t = 127 + 63 * (
            np.cos((X * np.cos(a) + Y * np.sin(a)) * 2 * np.pi / c)
            + np.cos((Y * np.cos(a) - X * np.sin(a)) * 2 * np.pi / c)
        )
        return np.where(g > t, 255, 0).astype(np.float32)
    if v < 0.8:
        b = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], np.float32) * 16 + 8
        return np.where(g > np.tile(b, (H // 4 + 1, W // 4 + 1))[:H, :W], 255, 0).astype(np.float32)
    return np.where(g > np.random.default_rng(r.randrange(1 << 30)).uniform(20, 235, (H, W)), 255, 0).astype(np.float32)


def grain(g, r, rng, k):
    """Salt and pepper, dust, and the grain of a dark photo."""
    H, W = g.shape
    v = r.random()
    if v < 0.7:
        m = rng.random((H, W), np.float32)
        q = r.uniform(0.004, 0.015 + 0.06 * k)
        g = np.where(m < q, r.uniform(0, 60), np.where(m > 1 - q * r.uniform(0.2, 1), 255, g)).astype(np.float32)
    if v > 0.45:
        for _ in range(int(r.uniform(60, 200 + 900 * k))):
            cv2.circle(g, (r.randrange(W), r.randrange(H)), r.choice([1, 1, 1, 2, 2, 3]), r.uniform(20, 140), -1)
    if v > 0.6:
        g = g + rng.normal(0, r.uniform(8, 18 + 22 * k), (H, W)).astype(np.float32)
    return g


def harm(p, r, rng, kinds, k, wild=False, desk=None):
    """wild: also the ink, the paper and the sensor of damage.py by chance, as for training."""
    kinds = set(kinds)
    H, W = p.h, p.w
    L, base = (
        p.lines,
        r.choice([252, 246, 238, 225, 205, 185]) if "faint" not in kinds else r.choice([250, 240, 225, 205]),
    )
    hs = float(np.median([np.median(l["bot"][:, 1] - l["top"][:, 1]) for l in L])) if L else 24.0
    g = paper(H, W, r, rng, base) if wild else np.full((H, W), base, np.float32) + noise(rng, H, W, 200) * 3
    if "through" in kinds:  # the back of the sheet, mirrored
        b = cv2.GaussianBlur(np.maximum(p.print, p.hand)[:, ::-1], (0, 0), r.uniform(0.8, 2.2))
        g -= np.roll(b, (r.randint(-H // 3, H // 3), r.randint(-60, 60)), (0, 1)) * (
            r.uniform(0.12, 0.2 + 0.3 * k) * (base - 40) / 255
        )
    g -= p.art.astype(np.float32) * ((base - 40) / 255 * (r.uniform(0.2, 0.8) if "faint" in kinds else 1))
    for a, hand in ((p.print, False), (p.hand, True)):
        if not a.any():
            continue
        a = a.astype(np.float32) / 255
        a = ink(a, r, rng, hand) if wild else a
        tone = r.uniform(5, 90) if hand else r.uniform(5, 60)
        if "faint" in kinds:
            tone = base - r.uniform(14 + 40 * (1 - k), 30 + 70 * (1 - k))
            a = a * np.clip(r.uniform(0.7, 1) + noise(rng, H, W, r.uniform(20, 200)) * 0.25 * k, 0.25, 1)
        g = g * (1 - a) + np.minimum(g, min(tone, base - 14)) * a
    if "stains" in kinds:
        g = patches(g, L, r, rng, k, old, r.randint(2, 3 + int(4 * k)))
    if "copy" in kinds:
        g = patches(g, L, r, rng, k, copier, r.randint(2, 3 + int(4 * k)))
    if "stamps" in kinds and L:
        for _ in range(r.randint(2, 4 + int(5 * k))):
            l = r.choice(L)
            i = r.randrange(K)
            x, y = l["top"][i]
            m = int(max(60, hs * 7))
            a, b, c, d = int(max(0, y - m)), int(min(H, y + m)), int(max(0, x - 1.5 * m)), int(min(W, x + 1.5 * m))
            q = g[a:b, c:d]
            if min(q.shape) > 40:
                g[a:b, c:d] = stamp(q, (0, int(y - a), 1, int(y - a + hs * r.uniform(1, 1.6))), r, rng)
    cover = np.maximum(p.print, p.hand)
    marks = [
        dict(
            m,
            quad=[
                [m["box"][0], m["box"][1]],
                [m["box"][2], m["box"][1]],
                [m["box"][2], m["box"][3]],
                [m["box"][0], m["box"][3]],
            ],
        )
        for m in p.marks
    ]
    if kinds & set(BEND):
        mx, my, light, fwd = bend(H, W, r, rng, kinds, k)
        desk = r.choice([60, 95, 140, 200]) if desk is None else desk
        g = cv2.remap(
            np.clip(g, 0, 255),
            mx,
            my,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=desk if desk != "paper" else base,
        )
        g = g + light * (g / 255)
        cover = cv2.remap(cover, mx, my, cv2.INTER_LINEAR)
        pts = [np.concatenate([l["top"], l["bot"]]) for l in L] + [np.float32(m["quad"]) for m in marks]
        q = np.split(fwd(np.concatenate(pts)), np.cumsum([len(a) for a in pts])[:-1]) if pts else []
        L = [dict(l, top=a[:K], bot=a[K:]) for l, a in zip(L, q)]
        marks = [dict(m, quad=a.tolist()) for m, a in zip(marks, q[len(L) :])]
    if "shadow" in kinds:
        g = shadow(g, r, k)
    if "specks" in kinds:
        g = grain(g, r, rng, k)
    if "halftone" in kinds:
        g = screen(g, r, k)
    s = 1.0
    if wild:
        g, s = sensor(np.clip(g, 0, 255), r, rng, max(hs, 14), max(20, base - 80))
        s = max(s, 1e-3)
    g = np.clip(g, 0, 255).astype(np.uint8)
    L = [dict(l, top=np.float32(l["top"]) * s, bot=np.float32(l["bot"]) * s) for l in L]
    marks = [dict(m, quad=(np.float32(m["quad"]) * s).tolist()) for m in marks]
    cover = cv2.resize(cover, g.shape[::-1], interpolation=cv2.INTER_AREA) if s != 1 else cover
    shown(g, cover, L)
    return g, L, marks


def shown(g, cover, L):
    """seen: how the line's own ink still stands out of the picture, at its own place (gen.py's measure, on the page)."""
    H, W = g.shape
    for l in L:
        y0, y1, x0, x1 = l["top"][:, 1].min(), l["bot"][:, 1].max(), l["top"][0][0], l["top"][-1][0]
        h = float(np.median(l["bot"][:, 1] - l["top"][:, 1]))
        m = 0.35 * h
        a, b, c, d = int(max(0, y0 - m)), int(min(H, y1 + m)), int(max(0, x0 - m)), int(min(W, x1 + m))
        l["seen"] = 0.0
        if b - a < 4 or d - c < 4 or h < 2:
            continue
        f = 255 - g[a:b, c:d].astype(np.float32)
        t = cover[a:b, c:d].astype(np.float32)
        X = np.arange(c, d)
        u, v = np.interp(X, l["top"][:, 0], l["top"][:, 1]), np.interp(X, l["bot"][:, 0], l["bot"][:, 1])
        Y = np.arange(a, b)[:, None]
        own = (Y > u[None] - 0.15 * h) & (Y < v[None] + 0.15 * h) & (X > x0 - 1) & (X < x1 + 1)
        n = max(3, int(1.5 * h)) | 1
        s = max(0.5, h / 30)
        f, t = cv2.GaussianBlur(f, (0, 0), s), cv2.GaussianBlur(t, (0, 0), s)
        f, t = (f - cv2.blur(f, (n, n))) * own, (t - cv2.blur(t, (n, n))) * own
        e = float((f * f).sum() * (t * t).sum())
        l["seen"] = abs(float((f * t).sum() / np.sqrt(e))) if e > 1 else 0.0


def sample(m, kept, r, rng, val=False):
    """A sheet as training sees it: (kind of paper, what was done, grey, lines, marks). A third is clean, for what Indra already finds."""
    from training.finder.sheets import VAL

    other = r.random() < 0.22
    p = (
        Kept(r.choice(kept))
        if kept and not other and r.random() < 0.25
        else m.make(r.choice(VAL if val else TRAIN), other)
    )
    if r.random() < (0.6 if other else 0.25):
        g, L, M = harm(p, r, rng, ["tilt"] if r.random() < 0.3 else [], 0.0, desk="paper")
        return p, "clean", g, L, M
    ks = r.sample(KINDS, r.choice([1, 1, 2, 2, 3, 4]))
    k = r.random() ** 0.8 * (0.6 if len(ks) > 2 else 1)
    if "tilt" in ks and r.random() < 0.7:
        ks.remove("tilt")  # Indra turns the page level first: what is left is small
    g, L, M = harm(p, r, rng, ks, k, wild=r.random() < 0.6, desk="paper" if r.random() < 0.5 else None)
    return p, "+".join(sorted(ks)) or "worn", g, L, M


def draw(g, L, M=(), boxes=()):
    v = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    for l in L:
        cv2.polylines(
            v,
            [np.int32(np.concatenate([l["top"], l["bot"][::-1]]))],
            True,
            (0, 150, 0) if l["seen"] > 0.3 else (0, 0, 255),
            1,
        )
    for m in M:
        cv2.polylines(v, [np.int32(m["quad"])], True, (0, 160, 230), 1)
    for b in boxes:
        cv2.rectangle(v, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (230, 60, 0), 1)
    return v


if __name__ == "__main__":
    import time

    m = Maker("train", 5)
    ims = []
    for i, k in enumerate(sys.argv[3:] or KINDS):
        r, rng = random.Random(i), np.random.default_rng(i)
        m.r = random.Random(i + 9)
        p = m.make(TRAIN[i % len(TRAIN)])
        t = time.time()
        g, L, M = harm(p, r, rng, [k], 0.8)
        t = time.time() - t
        o = [l["seen"] for l in L]
        print(f"{k:9} {p.kind:9} {t:.2f} s, seen {np.mean(o):.2f}")
        v = draw(g, L, M)
        f = 760 / v.shape[0]
        ims.append(cv2.resize(v, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))
    n = (len(ims) + 1) // 2
    R = [np.concatenate(ims[i : i + n], 1) for i in range(0, len(ims), n)]
    W = max(x.shape[1] for x in R)
    cv2.imwrite(sys.argv[2], np.concatenate([np.pad(x, ((0, 0), (0, W - x.shape[1]), (0, 0))) for x in R]))
