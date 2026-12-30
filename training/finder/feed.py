"""Pages for training, made while it trains, beside it, on the processor.

python -m training.finder.feed serve DIR WORKERS SEED      keeps DIR stocked with packs of eight pages; ends when its parent does
python -m training.finder.feed val                         the pages a checkpoint is chosen on -> val.npz, with what the published finder finds on them
python -m training.finder.feed show OUT.png [N]            what the network is given, and its targets, to look at
"""

import glob
import json
import os
import random
import sys
import time

T = os.environ.get("OMP_NUM_THREADS", "1")
os.environ["OMP_NUM_THREADS"] = "1" if sys.argv[1:2] == ["serve"] else T
import cv2
import numpy as np

from training.finder.harm import sample
from training.finder.sheets import D, Maker
from training.config import READER

sys.path.insert(0, READER)
from targets import encode

H, W, B, STOCK = 1024, 768, 8, 24


def seen_as(g, L, r):
    """The scale the finder would meet this page at: 1024 long, larger for small print by Indra's own rule; a little of both around it."""
    s = 1024 / max(g.shape)
    h = float(np.median([np.median(l["bot"][:, 1] - l["top"][:, 1]) for l in L])) * s if L else 12.0
    if h < 9 and r.random() < 0.75:
        s = min(2048 / max(g.shape), s * 12 / max(h, 1.0))
    return s * r.uniform(0.8, 1.25)


def cut(g, L, M, r):
    s = seen_as(g, L, r)
    h, w = max(1, round(g.shape[0] * s)), max(1, round(g.shape[1] * s))
    q = cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y, x = r.randint(0, max(0, h - H)), r.randint(0, max(0, w - W))
    q = q[y : y + H, x : x + W]
    a = np.zeros((H, W), np.uint8)
    a[: q.shape[0], : q.shape[1]] = 255 - q
    return a, encode(L, M, s, (H, W), q.shape, (x, y))


def worker(d, i, seed, parent):
    r, rng = random.Random(seed * 1000 + i), np.random.default_rng(seed * 1000 + i)
    m, kept, n = Maker("train", seed * 1000 + i), sorted(glob.glob(D + "/papers/*.npz")), 0
    m.r = r
    while os.getppid() == parent:
        if len(glob.glob(d + "/*.npz")) >= STOCK:
            time.sleep(0.5)
            continue
        z = {k: [] for k in ("x", "core", "dist", "weight", "pic", "pw", "kind")}
        while len(z["x"]) < B:
            try:
                p, what, g, L, M = sample(m, kept, r, rng)
            except (cv2.error, ValueError, IndexError, ZeroDivisionError, AssertionError) as e:
                print("a page was left out:", repr(e)[:200], flush=True)
                continue
            a, (core, dist, w, pic, pw) = cut(g, L, M, r)
            for k, v in zip(
                z,
                (
                    a,
                    core.astype(np.uint8),
                    dist.astype(np.float16),
                    (w * 50).astype(np.uint8),
                    pic.astype(np.uint8),
                    pw.astype(np.uint8),
                    (2 if L and L[0]["other"] else 1) if what == "clean" else 0,
                ),
            ):
                z[k].append(v)
        if not os.path.isdir(d):
            return  # the training has ended
        f = f"{d}/.{seed}-{i}-{n}.npz"
        np.savez(f, **{k: np.stack(v) for k, v in z.items()})
        os.replace(f, f"{d}/{seed}-{i}-{n:06}.npz")
        n += 1


def val():
    """120 pages with faces, hands, languages and one kind of paper that training never has. Made in parts; goes on where it stopped."""
    from indra_ocr.det_post import decode, page_to_input
    from training.finder.net import M as MODELS, session

    s = session(MODELS + "/det.onnx", 1)
    t0 = time.time()
    d = D + "/val"
    os.makedirs(d, exist_ok=True)
    m = None
    for i in range(120):
        f = f"{d}/{i}.npz"
        if os.path.exists(f):
            continue
        if time.time() - t0 > 40:
            print("more")
            return
        m = m or Maker("val", 0)
        r, rng = random.Random(700 + i), np.random.default_rng(700 + i)
        m.r = r
        while True:
            p, what, g, L, M = sample(m, [], r, rng, val=True)
            if (
                (what == "clean") == (i % 4 == 0)
                and L
                and (i % 4 or L[0]["other"] == (i % 8 == 0))
                and (i % 4 == 0 or not L[0]["other"])
            ):
                break
        k = seen_as(g, L, random.Random(0)) / random.Random(0).uniform(0.8, 1.25)
        side = int(max(g.shape) * k) // 32 * 32
        x, k = page_to_input(g, max(side, 64))
        b = decode(s.run(None, {"x": x[None, None]})[0][0])
        T = dict(
            what=what,
            kind=p.kind,
            other=bool(L[0]["other"]),
            marks=[dict(kind=q["kind"], quad=(np.float32(q["quad"]) * k).tolist()) for q in M],
            lines=[
                dict(
                    top=(l["top"] * k).tolist(),
                    bot=(l["bot"] * k).tolist(),
                    n=l["n"],
                    cell=bool(l["cell"]),
                    seen=l["seen"],
                    by=l["by"],
                )
                for l in L
            ],
        )
        np.savez_compressed(f, x=(x * 255).round().astype(np.uint8), pub=b, truth=json.dumps(T))
    z = [np.load(f"{d}/{i}.npz") for i in range(120)]
    np.savez(
        D + "/val.npz",
        px=np.concatenate([q["x"].ravel() for q in z]),
        hw=np.int32([q["x"].shape for q in z]),
        pub=np.concatenate([q["pub"] for q in z]),
        n=np.int32([len(q["pub"]) for q in z]),
        truth=np.array([str(q["truth"]) for q in z]),
    )
    print("val.npz", os.path.getsize(D + "/val.npz") / 1e6, "MB")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "val":
        val()
    if a[0] == "show":
        r, rng = random.Random(4), np.random.default_rng(4)
        m = Maker("train", 4)
        m.r = r
        kept = glob.glob(D + "/papers/*.npz")
        ims = []
        for i in range(int(a[2]) if len(a) > 2 else 10):
            t = time.time()
            p, what, g, L, M = sample(m, kept, r, rng)
            t1 = time.time()
            x, (core, dist, w, pic, pw) = cut(g, L, M, r)
            print(p.kind, what, g.shape, len(L), f"{t1 - t:.2f} + {time.time() - t1:.2f} s")
            v = cv2.cvtColor(255 - x, cv2.COLOR_GRAY2BGR)
            up = lambda q: cv2.resize(q.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)[..., None]
            v = v * (1 - 0.5 * up(core)) + 0.5 * up(core) * np.float32([0, 190, 0])
            v = v * (1 - 0.3 * up(w == 0)) + 0.3 * up(w == 0) * np.float32([0, 0, 255])
            v = v * (1 - 0.3 * up(pic)) + 0.3 * up(pic) * np.float32([255, 0, 0])
            ims.append(cv2.resize(v, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
        n = (len(ims) + 1) // 2
        ims += [ims[0] * 0] * (2 * n - len(ims))
        cv2.imwrite(a[1], np.concatenate([np.concatenate(ims[i : i + n], 1) for i in (0, n)]))
    if a[0] == "serve":
        import multiprocessing as mp

        os.makedirs(a[1], exist_ok=True)
        me = os.getpid()
        boss = os.getppid()
        ps = [mp.Process(target=worker, args=(a[1], i, int(a[3]), me), daemon=True) for i in range(int(a[2]))]
        [p.start() for p in ps]
        while os.getppid() == boss and any(p.is_alive() for p in ps):
            time.sleep(1)
