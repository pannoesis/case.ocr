"""Paper that does not lie flat: curl, twist, crumple, folds and a tilted camera, with the light that goes with each.

twist(g, r, rng, k)      a grey line picture -> (the same, twisted; where its words now are). k: 0 mild .. 1 severe
python -m training.recogniser.twist test OUT.npz    the real test lines twisted, for scoring only
"""

import random, sys
import cv2, numpy as np
from training.recogniser.damage import noise, sensor
from training.recogniser.wear import copier, old

KINDS = ("twist", "copier", "old", "all")

cv2.setNumThreads(1)


def twist(g, r, rng, k, box):
    """box: the words' box in g. Everything is measured in the words' own height, so it looks alike at any size."""
    x0, y0, x1, y1 = box
    h = max(8, y1 - y0)
    H, W = g.shape
    pad = int(h * (1.2 + 1.6 * k))
    g = cv2.copyMakeBorder(g, pad, pad, 0, 0, cv2.BORDER_REPLICATE).astype(np.float32)
    H = g.shape[0]
    mid = pad + (y0 + y1) / 2
    x = np.arange(W, dtype=np.float32)
    u = (x - W / 2) / h  # along the line, in letters' heights
    dy, light = np.zeros(W, np.float32), np.zeros(W, np.float32)
    kinds = r.sample(["curl", "tilt", "camera", "fold", "crumple"], r.choice([1, 2, 2, 3]))
    if "tilt" in kinds:
        dy += u * np.tan(np.radians(r.uniform(0.6, 1.5 + 2.5 * k) * r.choice([-1, 1])))
    if "curl" in kinds:  # a book's spine, or a sheet that was rolled
        a, c, s = r.uniform(0.15, 0.3 + 0.7 * k), r.uniform(-0.1, 1.1) * W, r.uniform(0.12, 0.5) * W
        w = (
            np.exp(-(((x - c) / s) ** 2))
            if r.random() < 0.6
            else 0.5 * np.sin(x / W * np.pi * r.uniform(0.8, 3) + r.uniform(0, 6))
        )
        w = w.astype(np.float32)
        dy += r.choice([-1, 1]) * a * w
        light += np.gradient(w) * s * r.uniform(-70, 70) * (0.4 + k)
    if "fold" in kinds:  # the sheet breaks at a crease and goes on at an angle
        for _ in range(r.choice([1, 1, 2, 3])):
            c = r.uniform(0.05, 0.95) * W
            a = r.uniform(0.4, 1 + 2 * k) * r.choice([-1, 1])
            dy += np.where(x > c, (x - c) / h * np.tan(np.radians(a)), 0).astype(np.float32)
            d = np.abs(x - c) / h
            light += np.exp(-d / r.uniform(0.03, 0.12)) * r.uniform(-90, 60) * (0.5 + 0.5 * k) + np.where(
                x > c, r.uniform(-25, 12) * k, 0
            )
    dy -= dy.mean()
    lim = 1 + 1.4 * k
    m = np.abs(dy).max()
    if m > lim:
        dy *= lim / m
    X, Y = np.meshgrid(x, np.arange(H, dtype=np.float32))
    sc = np.ones(W, np.float32)
    if "camera" in kinds:
        sc = 1 + (x / W - 0.5) * r.uniform(-1, 1) * (0.3 + 0.5 * k)
        X = X + (Y - mid) * r.uniform(-0.35, 0.35) * k
    X = X - np.gradient(dy)[None] * (Y - mid) * h * 0.5  # letters lean with the paper
    Yy = (Y - mid) / sc[None] + mid - dy[None] * h
    shade = np.repeat(light[None].astype(np.float32), H, 0)
    if "crumple" in kinds:
        f = sum(noise(rng, H, W, h * c) * c for c in (1.2, 2.5, 5)) / 5
        amp = r.uniform(0.03, 0.05 + 0.09 * k)
        Yy = Yy + f * h * amp
        X = X + noise(rng, H, W, h * 3) * h * amp
        shade = shade + (np.gradient(f, axis=1) * h + np.gradient(f, axis=0) * h) * r.uniform(10, 35) * (0.4 + k)
    mp = X.astype(np.float32), Yy.astype(np.float32)
    ink = np.zeros(g.shape, np.float32)
    q = g[pad : H - pad]
    bg = cv2.resize(
        cv2.medianBlur(cv2.resize(q.astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 15),
        q.shape[::-1],
    )
    e = np.clip(bg.astype(np.float32) - q, 0, None)
    e[: max(0, int(y0 - 0.5 * h))] = 0
    e[int(y1 + 0.5 * h) :] = 0
    ink[pad : H - pad] = e
    out, e = cv2.remap(g, *mp, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), cv2.remap(ink, *mp, cv2.INTER_LINEAR)
    on = e > max(18.0, 0.4 * np.percentile(e, 99.5))
    a, b = np.flatnonzero(on.sum(1) > max(1, 0.02 * on.sum(1).max())), np.flatnonzero(on.any(0))
    if len(a) < 5 or len(b) < 5:
        return None
    paper = float(np.median(out))
    out = out + shade * (out / max(paper, 1))  # shade falls on paper more than on ink
    return np.clip(out, 0, 255), (int(b[0]), int(a[0]), int(b[-1]) + 1, int(a[-1]) + 1), e, paper


def bare(g):
    """The paper behind the words."""
    q = cv2.resize(np.clip(g, 0, 255).astype(np.uint8), None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(cv2.medianBlur(q, 21), (0, 0), 3), g.shape[::-1]).astype(np.float32)


def hard(g, box, r, rng, k, kind="all"):
    """Twisted, then photographed or scanned. Again if a person could no longer read it: (picture, box)."""
    for _ in range(6):
        t = twist(g, r, rng, k if kind in ("twist", "all") else 0.05, box)
        if t is None:
            continue
        p, b, e, paper = t
        h0 = box[3] - box[1]
        for f, n in ((old, "old"), (copier, "copier")):
            if kind == n or kind == "all" and r.random() < 0.6:
                p = f(
                    p,
                    bare(p),
                    (b[0], (b[1] + b[3] - h0) / 2, b[2], (b[1] + b[3] + h0) / 2),
                    r,
                    rng,
                    k * (0.7 if kind == "all" else 1),
                )
        h = b[3] - b[1]
        tone = float(np.percentile(e, 99.5))
        q, s = sensor(p, r, rng, max(10, box[3] - box[1]), max(20, tone))
        c = cv2.resize(e, q.shape[::-1], interpolation=cv2.INTER_AREA)
        z = 255 - q.astype(np.float32)
        f = max(3, int((box[3] - box[1]) * s)) | 1
        y0, y1, x0, x1 = (int(v * s) for v in (b[1], b[3], b[0], b[2]))
        u, v = (
            (m - cv2.blur(m, (f, f)))[max(0, y0) : y1 + 1, x0 : x1 + 1]
            for m in (cv2.GaussianBlur(c, (0, 0), 1), cv2.GaussianBlur(z, (0, 0), 1))
        )
        if float((u * v).sum() / (np.sqrt((u * u).sum() * (v * v).sum()) + 1e-6)) < 0.45:
            continue
        j = lambda w: r.gauss(0, w) * h * s
        return q, (b[0] * s + j(0.06), b[1] * s - abs(j(0.04)), b[2] * s + j(0.06), b[3] * s + abs(j(0.04)))
    return None


if __name__ == "__main__":
    import multiprocessing as mp, real
    from indra_ocr.rec_preproc import crop_line
    from training.recogniser.straight import straight

    def one(a):
        i, (r, g, kind) = a
        R, N = random.Random(9000 + i), np.random.default_rng(9000 + i)
        h = hard(g, real.ink_box(g), R, N, R.uniform(0.2, 1), kind)
        if h is None:
            return None
        q, b = h
        q2, b2 = straight(q, b)
        return (
            [(np.asarray(crop_line(*v, height=32, max_width=4096)) * 255).astype(np.uint8) for v in ((q, b), (q2, b2))],
            real.norm(r["t"].replace("\ufeff", "")),
            r["k"] + "-" + kind,
            q,
        )

    n = {"typed": 0, "handwritten": 0}
    L = []
    for r, g in real.load("test"):
        if n[r["k"]] < 250:
            n[r["k"]] += 1
            L += [(r, g, v) for v in KINDS]
    with mp.Pool(5) as p:
        q = [a for a in p.imap(one, list(enumerate(L)), chunksize=16) if a]
    for v, name in ((0, "plain"), (1, "straight")):
        np.savez(
            sys.argv[2].replace(".npz", f"_{name}.npz"),
            px=np.concatenate([a[0][v] for a in q], 1),
            w=np.array([a[0][v].shape[1] for a in q], np.int32),
            t=np.array([a[1] for a in q]),
            k=np.array([a[2] for a in q]),
        )
    print(len(L), "lines,", len(q), "kept as still readable")
    T = (
        [a[3] for a in q if a[2].startswith("typed")][:48:4]
        + [a[3] for a in q if a[2].startswith("typed")][1:48:4]
        + [a[3] for a in q if a[2].startswith("typed")][2:48:4]
    )
    T = T[::3]
    im = np.full((160 * len(T), 1300), 128, np.uint8)
    y = 0
    for t in T:
        k = min(1300 / t.shape[1], 150 / t.shape[0])
        t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        im[y : y + t.shape[0], : t.shape[1]] = t
        y += t.shape[0] + 8
    cv2.imwrite(sys.argv[3], im[:y])
