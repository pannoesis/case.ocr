"""What the Amharic reader must not lose: lines in other languages, in the shape train.py reads.

  python -m training.recogniser.keep        data/keep_train.npz (mixed into training) and data/eval_keep.npz (languages and lines never trained on)

Only lines whose every character the reader can write; the gate's own drawings are used again.
"""

import collections, glob, numpy as np, torch
from training.recogniser.gate import label
from training.config import DATA

D = f"{DATA}/"
at = {c: i + 1 for i, c in enumerate(torch.load(D + "indra_world.pt", weights_only=True)["chars"])}


def pick(fs, most):
    px, w, y, n, t, k = [], [], [], [], [], []
    for f in fs:
        z = np.load(f)
        o = np.concatenate(([0], np.cumsum(z["w"], dtype=np.int64)))
        P, e = z["px"], label(z["t"])
        for i, s in enumerate(z["t"]):
            s = " ".join(str(s).split())
            T = (int(z["w"][i]) + 3) // 4
            if e[0][i] or not e[1][i] or not s or any(c not in at for c in s):
                continue
            if len(s) + sum(a == b for a, b in zip(s, s[1:])) > T:
                continue
            px.append(P[:, o[i] : o[i + 1]])
            w.append(z["w"][i])
            y += [at[c] for c in s]
            n.append(len(s))
            t.append(s)
            k.append("english-digits" if s.isascii() else "other-scripts")
    ix = np.random.default_rng(3).permutation(len(w))[:most]
    yo = np.concatenate(([0], np.cumsum(n)))
    return dict(
        px=np.concatenate([px[i] for i in ix], 1),
        w=np.array([w[i] for i in ix], np.int32),
        y=np.concatenate([np.array(y[yo[i] : yo[i + 1]], np.int32) for i in ix]),
        n=np.array([n[i] for i in ix], np.int32),
        t=np.array([t[i] for i in ix]),
        k=np.array([k[i] for i in ix]),
    )


a = pick(sorted(glob.glob(D + "gate_train*.npz")), 60000)
np.savez(D + "keep_train.npz", **{c: a[c] for c in ("px", "w", "y", "n")})
b = pick([D + "gate_held.npz"], 500)
np.savez(D + "eval_keep.npz", **b)
print(
    "to train beside Amharic:",
    len(a["w"]),
    collections.Counter(a["k"].tolist()),
    "| to test:",
    len(b["w"]),
    collections.Counter(b["k"].tolist()),
)
