"""The gate: is this line Ethiopic? Trained on every script, so that no other language ever leaves Indra's own path.

python -m training.recogniser.others make data/training/gate_train.npz 200000 6 1      its lines, half Ethiopic, half other
python -m training.recogniser.gate train MINUTES                                       -> runs/gate/gate.pt
python -m training.recogniser.gate test [CHECKPOINT]                                   languages it has never seen
python -m training.recogniser.gate export CHECKPOINT models/gate_ethiopic.onnx
"""

import glob
import math
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config import DATA, RUNS


class Residual(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b)
        self.c2, self.b2 = nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b)
        same = a == b and stride == 1
        self.skip = None if same else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        y = self.b2(self.c2(F.relu(self.b1(self.c1(x)))))
        return F.relu(y + (x if self.skip is None else self.skip(x)))


class Gate(nn.Module):
    """A small picture network; attention picks the letters that tell the script. Gives a logit."""

    def __init__(self, c=(16, 32, 48, 96)):
        super().__init__()
        self.eye = nn.Sequential(
            nn.Conv2d(1, c[0], 3, 1, 1, bias=False),
            nn.BatchNorm2d(c[0]),
            nn.ReLU(),
            Residual(c[0], c[1], 2),
            Residual(c[1], c[2], 2),
            Residual(c[2], c[3], (2, 1)),
            Residual(c[3], c[3]),
        )
        self.flat = nn.Conv2d(c[3], 128, (4, 3), padding=(0, 1))
        self.a, self.v = nn.Conv1d(128, 1, 1), nn.Conv1d(128, 1, 1)

    def forward(self, x, widths):
        e = F.gelu(self.flat(self.eye(x)).squeeze(2))
        frames = e.shape[2]
        lengths = torch.div(widths + 3, 4, rounding_mode="floor").clamp(max=frames)
        line = torch.arange(frames, device=x.device)[None] < lengths[:, None]
        weight = self.a(e).squeeze(1).masked_fill(~line, -1e4).softmax(-1)
        return (self.v(e).squeeze(1) * weight).sum(-1)


class Chance(nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    def forward(self, x, widths):
        return self.gate(x, widths).sigmoid()


def label(texts):
    """(Ethiopic, sure), judged on letters only: a row of figures with two Amharic words is an Amharic line.
    A few Ethiopic letters in a line of another script is neither, so it is not used."""
    e = np.array([sum(0x1200 <= ord(c) <= 0x139F and c.isalpha() for c in str(t)) for t in texts])
    n = np.array([sum(c.isalpha() for c in str(t)) for t in texts])
    return (e >= 1) & (e >= 0.3 * n), (e == 0) | (e >= 0.3 * n)


class Set:
    def __init__(self, *files):
        zs = [np.load(f) for f in files]
        self.px = np.concatenate([z["px"] for z in zs], 1)
        self.w, self.k, self.t = (np.concatenate([z[c] for z in zs]) for c in "wkt")
        self.at = np.concatenate(([0], np.cumsum(self.w, dtype=np.int64)))
        self.y, self.sure = label(self.t)

    def batch(self, ix, dev, widest=640, rng=None):
        W = min(widest, math.ceil(self.w[ix].max() / 8) * 8)
        x, w = np.zeros((len(ix), 1, 32, W), np.float32), np.zeros(len(ix), np.int64)
        for i, j in enumerate(ix):
            n = min(W, self.w[j])
            s = self.at[j] + (rng.integers(0, self.w[j] - n + 1) if rng is not None else 0)
            x[i, 0, :, :n], w[i] = self.px[:, s : s + n], n
        return torch.from_numpy(x).to(dev) / 255, torch.from_numpy(w).to(dev)


@torch.no_grad()
def scores(gate, lines, dev):
    p, order = np.zeros(len(lines.w)), np.argsort(lines.w)
    gate.eval()
    for i in range(0, len(order), 128):
        ix = order[i : i + 128]
        p[ix] = gate(*lines.batch(ix, dev)).sigmoid().float().cpu().numpy()
    return p


def train(minutes, dev):
    from training.record import Run

    run = Run("gate", {"minutes": minutes, "batch": 128, "lr": 2e-3})
    lines, gate, rng = Set(*sorted(glob.glob(f"{DATA}/gate_train*.npz"))), Gate().to(dev), np.random.default_rng(0)
    optimiser = torch.optim.AdamW(gate.parameters(), 2e-3, weight_decay=0.02)
    start, use, step = time.time(), np.flatnonzero(lines.sure), 0
    while time.time() - start < minutes * 60:
        gate.train()
        q = rng.choice(use, 8192)
        q = q[np.argsort(lines.w[q])]
        for i in rng.permutation(64):
            ix = q[i * 128 : i * 128 + 128]
            x, w = lines.batch(ix, dev, 480, rng)
            y = torch.from_numpy(lines.y[ix]).float().to(dev)
            x = (x * (1 + 0.3 * torch.randn(len(ix), 1, 1, 1, device=dev)) + 0.05 * torch.randn_like(x)).clamp(0, 1)
            loss = F.binary_cross_entropy_with_logits(gate(x, w), y * 0.98 + 0.01)
            done = min(1, (time.time() - start) / (minutes * 60))
            for g in optimiser.param_groups:
                g["lr"] = 2e-3 * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            step += 1
    torch.save(gate.state_dict(), f"{run.dir}/gate.pt")
    run.say(step, "steps, loss", round(loss.item(), 4))
    run.finish()
    return f"{run.dir}/gate.pt"


def load(path, dev="cpu"):
    gate = Gate().to(dev)
    gate.load_state_dict(torch.load(path, weights_only=True, map_location=dev))
    return gate.eval()


def test(path, dev):
    lines = Set(f"{DATA}/gate_held.npz")
    p, y = scores(load(path, dev), lines, dev)[lines.sure], lines.y[lines.sure]
    print(int(y.sum()), "Ethiopic lines,", int((~y).sum()), "in", len(set(lines.k[lines.sure][~y])), "unseen languages")
    for t in (0.5, 0.9, 0.95, 0.98):
        print(f"  gate {t}: {int((p[~y] > t).sum())} others let through; Ethiopic kept {100 * (p[y] > t).mean():.1f}%")


def export(path, out):
    import onnxruntime as ort

    net = Chance(load(path)).eval().requires_grad_(False)
    example = torch.rand(2, 1, 32, 320), torch.tensor([320, 200])
    axes = {"x": {0: "B", 3: "W"}, "widths": {0: "B"}, "p": {0: "B"}}
    torch.onnx.export(
        net,
        example,
        out,
        input_names=["x", "widths"],
        output_names=["p"],
        opset_version=17,
        dynamo=False,
        dynamic_axes=axes,
    )
    x, w = np.random.default_rng(0).random((3, 1, 32, 480), np.float32), np.array([480, 300, 90])
    p = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, {"x": x, "widths": w})[0]
    off = np.abs(p - net(torch.from_numpy(x), torch.from_numpy(w)).numpy()).max()
    assert off < 1e-4, ("the exported file differs", off)


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if sys.argv[1] == "train":
        test(train(float(sys.argv[2]), dev), dev)
    elif sys.argv[1] == "test":
        test(sys.argv[2] if len(sys.argv) > 2 else f"{RUNS}/gate/gate.pt", dev)
    else:
        export(*sys.argv[2:4])
