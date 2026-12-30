"""How well a label fits a picture, on a scale that does not punish hard handwriting.

The reader gives every frame a chance for every character. A label is laid over the frames by CTC
(forced alignment) and pays, frame by frame, for each place the reader would rather have read
something else. A hard hand pays a lot even for the right label, so the price alone says little.
What it is worth: the same picture is also given strangers, other people's text of the same length,
and the label's price is told as a share of theirs. 0: read exactly so. 1: no better than a stranger.
"""

import os

from training.config import RUNS

os.environ.setdefault("NUMBA_CACHE_DIR", f"{RUNS}/numba")
import numba
import numpy as np
import torch

from training.recogniser.model import Rec

SPACE = 1  # the id of " ": index 0 of the vocabulary, plus one


def reader(path):
    """A training checkpoint, or Indra as published (indra_world.pt)."""
    ck = torch.load(path, weights_only=True, map_location="cpu")
    net = Rec()
    net.load_state_dict(ck["ema"] if "ema" in ck else ck["sd"])
    return net.eval()


@torch.no_grad()
def frames(net, xs):
    """Log chances [T, C] of each crop (uint8 [32, w]). A space counts as no letter: the labels
    of this data put spaces where the writer left none, and that is no fault of the line."""
    W = -(-max(x.shape[1] for x in xs) // 8) * 8
    q = torch.zeros(len(xs), 1, 32, W)
    for i, x in enumerate(xs):
        q[i, 0, :, : x.shape[1]] = torch.from_numpy(x.astype(np.float32) / 255)
    y, n = net(q, torch.tensor([x.shape[1] for x in xs]))
    out = []
    for a, t in zip(y, n):
        a = a[:t].log_softmax(-1)
        a[:, 0] = torch.logaddexp(a[:, 0], a[:, SPACE])
        a[:, SPACE] = -1e4
        out.append(a.numpy())
    return out


@numba.njit(cache=True)
def lay(d, y):
    """Cheapest CTC path of label y over prices d [T, C]: the state of each frame (odd: letter s // 2)."""
    T, S = d.shape[0], 2 * len(y) + 1
    a, back = np.full(S, 1e9), np.zeros((T, S), np.uint8)
    a[0] = d[0, 0]
    if S > 1:
        a[1] = d[0, y[0]]
    for t in range(1, T):
        b = np.full(S, 1e9)
        for s in range(max(0, S - 2 * (T - t)), min(S, 2 * t + 2)):
            v, k = a[s], 0
            if s > 0 and a[s - 1] < v:
                v, k = a[s - 1], 1
            if s > 1 and s % 2 and y[s // 2] != y[s // 2 - 1] and a[s - 2] < v:
                v, k = a[s - 2], 2
            b[s] = v + d[t, y[s // 2] if s % 2 else 0]
            back[t, s] = k
        a = b
    p = np.empty(T, np.int64)
    p[-1] = S - 1 if S < 2 or a[S - 1] <= a[S - 2] else S - 2
    for t in range(T - 1, 0, -1):
        p[t - 1] = p[t] - back[t, p[t]]
    return p


@numba.njit(cache=True)
def paid(d, y, p):
    v = np.empty(len(p))
    for t in range(len(p)):
        v[t] = d[t, y[p[t] // 2] if p[t] % 2 else 0]
    return v


def room(y):
    """Frames a label needs at the least."""
    return len(y) + int((y[1:] == y[:-1]).sum())


def free(lp):
    s = lp.argmax(-1)
    return s[(s != 0) & np.concatenate(([True], s[1:] != s[:-1]))]


def passed(lp, p):
    """The most letters the reader sees in one place where the label has none: words left out of it."""
    f = lp.argmax(-1)
    hit = np.flatnonzero((f != 0) & np.concatenate(([True], f[1:] != f[:-1])))
    on = np.concatenate(([-1], np.flatnonzero(p % 2), [len(p)]))
    # A letter and its spike may lie a frame apart, so the frames beside the label's own do not count.
    return int((np.searchsorted(hit, on[1:] - 1) - np.searchsorted(hit, on[:-1] + 2)).max())


class Strangers:
    """Other lines' text, end to end: any stretch of it is a wrong label of any length wanted."""

    def __init__(self, labels):
        self.ids = np.concatenate([y for y in labels if len(y)])

    def take(self, n, k, rng):
        return [self.ids[s : s + n] for s in rng.integers(0, max(1, len(self.ids) - n), k)]


def fit(lp, y, S, k=24, seed=0):
    """Label y (no spaces) on this picture, or None if it cannot fit in the frames.
    share, spread: its price as a share of strangers', and how far strangers differ among themselves.
    skip: letters seen in one place where the label has none.
    run: the same over stretches of about six letters [[share, spread], ...], for labels wrong in one place."""
    T = len(lp)
    if len(y) == 0 or room(y) > T:
        return None
    d = (lp.max(1, keepdims=True) - lp).astype(np.float32)
    p = lay(d, y)
    own = paid(d, y, p)
    them = np.array([paid(d, q, lay(d, q)) for q in S.take(len(y), k, np.random.default_rng(seed)) if room(q) <= T])
    if len(them) < 4:
        return None
    s = them.sum(1)
    m = s.mean() + 1e-3
    w = min(T, int(np.clip(round(6 * T / len(y)), 12, 64)))
    at = np.unique(np.linspace(0, T - w, max(1, round(3 * (T - w) / w) + 1)).astype(int))
    c = np.concatenate((np.zeros((len(them) + 1, 1)), np.cumsum(np.vstack((own, them)), 1)), 1)
    c = c[:, at + w] - c[:, at]
    b = c[1:].mean(0)
    ok = b > 0.4 * np.median(b)  # a stretch where strangers pay little says nothing
    run = np.stack((c[0] / (b + 1e-3), c[1:].std(0) / (b + 1e-3)), 1)[ok]
    return dict(
        share=round(float(own.sum() / m), 3),
        spread=round(float(s.std() / m), 3),
        skip=passed(lp, p),
        run=run.round(2).tolist(),
    )
