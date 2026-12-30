"""Real training lines, straightened and cut, with one writer in twelve held back.

python -m training.recogniser.build_real [WORKERS]    data/train_real.npz (px, w, y, n) and data/eval_newwriter.npz (writers never trained on, at most 400 of each kind)
"""

import multiprocessing as mp, os, random, sys, zlib
import cv2, numpy as np, torch
from training.recogniser import real
from training.recogniser.straight import straight
from indra_ocr.rec_preproc import crop_line
from training.recogniser.twist import KINDS, hard
from training.config import DATA as D

AT = {c: i + 1 for i, c in enumerate(torch.load(D + "/indra_world.pt", weights_only=True)["chars"])}
cv2.setNumThreads(1)
torch.set_num_threads(1)
held = lambda r: (
    zlib.crc32(
        (
            "held "
            + (
                r["w_id"]
                if r["w_id"].strip().lower() not in ("", "unknown")
                else "page " + r["f"].rsplit("_line_", 1)[0]
            )
        ).encode()
    )
    % 12
    == 0
)  # the same writers training/labels/clean.py keeps out of the letters


def crop(g, height=32):
    g, b = straight(g, real.ink_box(g))
    return crop_line(g, b, height=height, max_width=4096)


def cut(a):
    r, g = a
    t = real.norm("".join(c for c in r["t"] if c in AT or c.isspace()))
    x = (np.asarray(crop(g)) * 255).astype(np.uint8)
    T = (x.shape[1] + 3) // 4
    if not t or len(t) + sum(p == q for p, q in zip(t, t[1:])) > T or len(t) < 0.02 * T:
        return None
    return x, t, r["k"], held(r), r["w_id"]


def spoil(a):
    """The same real line off a twisted, copied or old sheet."""
    r, g = a
    s = zlib.crc32(r["f"].encode())
    R, N = random.Random(s), np.random.default_rng(s)
    t = real.norm("".join(c for c in r["t"] if c in AT or c.isspace()))
    h = hard(g, real.ink_box(g), R, N, R.uniform(0.1, 1), R.choice(KINDS)) if t else None
    if h is None:
        return None
    x = (np.asarray(crop_line(*straight(*h), height=32, max_width=4096)) * 255).astype(np.uint8)
    T = (x.shape[1] + 3) // 4
    return None if len(t) + sum(p == q for p, q in zip(t, t[1:])) > T else (x, t, r["k"], held(r), r["w_id"])


def save(p, q, named):
    d = dict(px=np.concatenate([a[0] for a in q], 1), w=np.array([a[0].shape[1] for a in q], np.int32))
    d |= (
        dict(t=np.array([a[1] for a in q]), k=np.array([a[2] for a in q]))
        if named
        else dict(
            y=np.concatenate([np.array([AT[c] for c in a[1]], np.int32) for a in q]),
            n=np.array([len(a[1]) for a in q], np.int32),
            s=np.array([0 if a[2] == "typed" else 4 for a in q], np.uint8),
        )
    )  # gen.py's numbers: print, real letters
    np.savez(p + ".new.npz", **d)
    os.replace(p + ".new.npz", p)


if __name__ == "__main__":
    LIMIT = next(
        (int(a[6:]) for a in sys.argv if a.startswith("limit=")), None
    )  # the first so many lines, to repeat an earlier pack
    OUT = next((a[4:] for a in sys.argv if a.startswith("out=")), "train_real")
    with mp.Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        q = list(p.imap(cut, real.load("train", limit=LIMIT), chunksize=32))
    bad = sum(a is None for a in q)
    q = [a for a in q if a]
    tr, ho = [a for a in q if not a[3]], [a for a in q if a[3]]
    hw = [a for a in ho if a[2] == "handwritten"][:400] + [a for a in ho if a[2] == "typed"][:400]
    save(f"{D}/{OUT}.npz", tr, False)
    if hw and "keep-test" not in sys.argv:
        save(D + "/eval_newwriter.npz", hw, True)
    print(
        len(tr),
        "to train,",
        sum(a[2] == "typed" for a in tr),
        "of them typed;",
        len(ho),
        "held back from",
        len({a[4] for a in ho}),
        "writers, tested on",
        len(hw),
        ";",
        bad,
        "unusable",
    )
    if (
        "damaged" in sys.argv
    ):  # train_real_worn.npz: every line twice, clean and damaged; eval_worn.npz: the held-back lines, damaged
        with mp.Pool(int(sys.argv[1])) as p:
            d = [a for a in p.imap(spoil, real.load("train", limit=LIMIT), chunksize=16) if a]
        save(f"{D}/{OUT}_worn.npz", tr + [a for a in d if not a[3]], False)
        print(len(d), "damaged copies")
        if not os.path.exists(D + "/eval_worn.npz"):
            b = [a for a in d if a[3]]
            save(
                D + "/eval_worn.npz",
                [a for a in b if a[2] == "handwritten"][:300] + [a for a in b if a[2] == "typed"][:300],
                True,
            )
