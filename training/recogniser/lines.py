"""Packed lines, as every npz of this training holds them, and how readings of them are scored.

px      [32, sum of widths]   uint8 ink, line after line
w       [N]                   the width of each
y, n                          labels as class numbers end to end, and the length of each   (training files)
t, k                          labels as text, and the kind of each line                    (test files)
s       [N]                   what drew each line, by the numbers of gen.py; under 3: print
"""

import math

import numpy as np
import torch

from training.recogniser.model import greedy


def distance(p, q):
    """Edits between two strings."""
    if not p or not q:
        return max(len(p), len(q))
    d = np.arange(len(q) + 1)
    q = np.array([ord(c) for c in q])
    for i, c in enumerate(p, 1):
        s = np.concatenate(([i], np.minimum(d[1:] + 1, d[:-1] + (q != ord(c)))))
        d = np.minimum.accumulate(s - np.arange(len(s))) + np.arange(len(s))  # insertions, in one pass
    return int(d[-1])


def batches(widths, pixels, rng=None):
    """Lines of like width together, so little of a batch is padding: at most `pixels` wide in all."""
    order = np.argsort(widths + (rng.integers(0, 40, len(widths)) if rng is not None else 0))
    out, i = [], 0
    while i < len(order):
        j = i + 1
        while j < len(order) and widths[order[i : j + 1]].max() * (j + 1 - i) <= pixels and j - i < 512:
            j += 1
        out.append(order[i:j])
        i = j
    if rng is not None:
        rng.shuffle(out)
    return out


class Lines:
    def __init__(self, path):
        with np.load(path) as z:
            z = {k: z[k] for k in z.files}
        self.px, self.w = z["px"], z["w"]
        self.at = np.concatenate(([0], np.cumsum(self.w, dtype=np.int64)))
        if "y" in z:
            self.y, self.n = z["y"], z["n"]
            self.y_at = np.concatenate(([0], np.cumsum(self.n, dtype=np.int64)))
        self.t, self.k, self.s = z.get("t"), z.get("k"), z.get("s")

    def mix(self, rng, printed, n=None):
        """Lines to train on, with this share of print among them: all that fit, or n drawn with repeats."""
        if self.s is None:
            return np.arange(len(self.w)) if n is None else rng.integers(0, len(self.w), n)
        P, H = np.flatnonzero(self.s < 3), np.flatnonzero(self.s >= 3)
        if not len(P) or not len(H):
            q = P if len(P) else H
            return q if n is None else rng.choice(q, n)
        if n is not None:
            k = int(round(n * printed))
            return np.concatenate([rng.choice(P, k), rng.choice(H, n - k)])
        m = min(len(P) / max(printed, 1e-9), len(H) / max(1 - printed, 1e-9))
        return np.concatenate([rng.permutation(P)[: int(m * printed)], rng.permutation(H)[: int(m * (1 - printed))]])

    def batch(self, ix, dev):
        x = np.zeros((len(ix), 1, 32, math.ceil(self.w[ix].max() / 8) * 8), np.uint8)
        for i, j in enumerate(ix):
            x[i, 0, :, : self.w[j]] = self.px[:, self.at[j] : self.at[j + 1]]
        x, w = torch.from_numpy(x), torch.from_numpy(self.w[ix].astype(np.int64))
        if dev == "cuda":
            x = x.pin_memory()
        return x.to(dev, non_blocking=True).float() / 255, w.to(dev)

    def labels(self, ix):
        y = np.concatenate([self.y[self.y_at[j] : self.y_at[j + 1]] for j in ix]).astype(np.int64)
        return torch.from_numpy(y), torch.from_numpy(self.n[ix].astype(np.int64))


@torch.no_grad()
def read(net, lines, chars, dev):
    """What the network reads in each line, with no letter model."""
    net.eval()
    out = [""] * len(lines.w)
    for ix in batches(lines.w, 64 * 1500):
        x, w = lines.batch(ix, dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            y, n = net(x, w)
        y, n = y.argmax(-1).cpu().numpy(), n.cpu().numpy()
        for i, j in enumerate(ix):
            out[j] = " ".join("".join(chars[c] for c in greedy(y[i, : n[i]])).split())
    return out


def error_rates(readings, lines):
    """{kind: (characters wrong in 100, the same with spaces left out)}"""
    sums = {}
    for p, t, k in zip(readings, lines.t, lines.k):
        t = str(t)
        s = sums.setdefault(str(k), [0, 0, 0, 0])
        s[0] += distance(p, t)
        s[1] += len(t)
        p, t = p.replace(" ", ""), t.replace(" ", "")
        s[2] += distance(p, t)
        s[3] += len(t)
    return {k: (round(100 * a / b, 2), round(100 * c / max(1, d), 2)) for k, (a, b, c, d) in sums.items()}
