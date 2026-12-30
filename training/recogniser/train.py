"""Fine-tune the reader on drawn lines, real lines and lines in other languages.

  python -m training.recogniser.gen serve SHARDS WORKERS         beside it: keeps SHARDS stocked with drawn lines
  python -m training.recogniser.train NAME --hours 2 --shards SHARDS [--start runs/X/final.pt] [--real .4] [--keep .1]

Writes runs/NAME/best.pt (least errors on writers and damaged pages never trained on), last.pt and final.pt.
The test files (DATA/eval_*.npz) are read once, at the start; none of them ever teaches.
"""

import argparse
import copy
import glob
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.config import DATA, START
from training.record import Run
from training.recogniser.lines import Lines, batches, error_rates, read
from training.recogniser.model import Rec

TESTS = "real synth forms keep newwriter worn".split()


def options():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--hours", type=float, default=1)
    a.add_argument("--shards", required=True, help="the folder gen.py keeps stocked; what is read is deleted")
    a.add_argument("--start", default="", help="a checkpoint to go on from; without it, Indra's published reader")
    a.add_argument("--lr", type=float, default=8e-4)
    a.add_argument("--wd", type=float, default=0.02)
    a.add_argument("--real", type=float, default=0, help="share of real lines")
    a.add_argument("--realfile", default=f"{DATA}/full_real.npz")
    a.add_argument(
        "--print", type=float, default=0.5, dest="printed", help="share of print, among drawn and real lines"
    )
    a.add_argument("--keep", type=float, default=0, help="share of lines in other languages, so they are not lost")
    a.add_argument("--aug", type=float, default=1.0, help="how strongly lines are changed on the card")
    a.add_argument("--pixels", type=int, default=64 * 700, help="the width of all lines of a batch together")
    a.add_argument("--every", type=int, default=500, help="steps between two looks at the test files")
    return a.parse_args()


def soften(x, widths, strength):
    """Cheap extra variety on the card, so one drawn line can be read several times."""
    B, _, H, W = x.shape
    dev = x.device
    one = (B, 1, 1, 1)
    x = x * (1 + 0.25 * strength * torch.randn(one, device=dev)) + 0.06 * strength * torch.randn(one, device=dev)
    x = x + torch.randn_like(x) * 0.05 * strength * torch.rand(one, device=dev)
    shift = (torch.rand(B, 1, 1, device=dev) - 0.5) * 2.4  # up or down by a pixel, and a slight stretch
    stretch = 1 + 0.12 * (torch.rand(B, 1, 1, device=dev) - 0.5)
    Y, X = torch.meshgrid(torch.linspace(-1, 1, H, device=dev), torch.linspace(-1, 1, W, device=dev), indexing="ij")
    grid = torch.stack([X.expand(B, H, W), Y[None] * stretch + shift / 16], -1)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=True)
    at = torch.arange(W, device=dev)[None]
    if torch.rand(1) < 0.5:  # hide a sliver: read from the rest
        middle, half = torch.rand(B, 1, device=dev) * widths[:, None], torch.rand(B, 1, device=dev) * 9 * strength
        x = x * ~((at > middle - half) & (at < middle + half))[:, None, None]
    return x.clamp(0, 1) * (at < widths[:, None])[:, None, None]


def choose(scores):
    """The one figure a checkpoint is chosen by: print and handwriting, clean and damaged, equally. None without both files."""
    v = [
        scores[f][k][0]
        for f in ("newwriter", "worn")
        if f in scores
        for k in ("handwritten", "typed")
        if k in scores[f]
    ]
    return round(sum(v) / 4, 3) if len(v) == 4 else None


class Pool:
    """The drawn lines in hand: new shards in, the oldest out, so no line is read for long."""

    def __init__(self, folder):
        self.folder, self.lines, self.made, self.waited = folder, {}, 0, 0

    def refill(self):
        """Takes what is there. With lines in hand it never waits for the drawing; returns the seconds it had to."""
        names, start = self.names(), self.waited
        while len(names) < 4 and len(self.lines) < 12:
            time.sleep(1)
            self.waited += 1
            names = self.names()
        names = names[:-1]  # the newest may still be being written
        for f in names[: max(1, len(names) - 24)] if len(names) > 24 else names[:1]:
            self.lines[f] = Lines(f)
            self.made += len(self.lines[f].w)
            os.remove(f)
        while len(self.lines) > 60:
            self.lines.pop(next(iter(self.lines)))
        return self.waited - start

    def names(self):
        return sorted(glob.glob(f"{self.folder}/*.npz"))

    def pick(self, rng):
        """The newest and up to three others."""
        k = list(self.lines)
        return [self.lines[k[i]] for i in {len(k) - 1, *rng.integers(0, len(k), 3).tolist()}]


def ctc(logits, frames, labels, lengths, doubtful):
    """The loss of a batch. `doubtful`: about one real label in twelve belongs to another line, so the worst fits teach nothing."""
    logp, labels, lengths = (
        F.log_softmax(logits.float(), -1).transpose(0, 1),
        labels.to(logits.device),
        lengths.to(logits.device),
    )
    if not doubtful:
        return F.ctc_loss(logp, labels, frames, lengths, zero_infinity=True)
    each = F.ctc_loss(logp, labels, frames, lengths, zero_infinity=True, reduction="none") / lengths.clamp(min=1)
    use = each <= each.detach().quantile(0.9) if len(each) > 9 else torch.ones_like(each, dtype=torch.bool)
    return each[use].mean()


def main():
    a = options()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    run = Run(a.name, vars(a))
    published = torch.load(START, weights_only=True)
    chars = [""] + published["chars"]
    net = Rec(drop=0.05)
    net.load_state_dict(torch.load(a.start, weights_only=True)["ema"] if a.start else published["sd"])
    net = net.to(dev)
    average = copy.deepcopy(net).eval().requires_grad_(False)  # the weights that are kept: a moving average
    optimiser = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))

    tests = {n: Lines(f"{DATA}/eval_{n}.npz") for n in TESTS if os.path.exists(f"{DATA}/eval_{n}.npz")}
    real = Lines(a.realfile) if a.real else None
    kept = Lines(f"{DATA}/keep_train.npz") if a.keep else None
    pool, losses, best, step, seen = Pool(a.shards), [], 1e9, 0, 0

    def measure(lr=0.0, loss=0.0):
        scores = {n: error_rates(read(average, t, chars, dev), t) for n, t in tests.items()}
        flat = {f"cer/{n}-{k}": v[0] for n, s in scores.items() for k, v in s.items()}
        run.figures(step, {**flat, "choose": choose(scores), "loss": loss, "lr": lr, "read": seen, "drawn": pool.made})
        run.say(f"{(time.monotonic() - start) / 60:.1f} min step {step} loss {loss:.4f} lr {lr:.1e} CER % {scores}")
        return scores

    def save(name, **more):
        torch.save({"ema": average.state_dict(), "arch": "indra", **more}, f"{run.dir}/{name}")

    start = time.monotonic()
    measure()
    start = time.monotonic()
    end = start + a.hours * 3600
    while time.monotonic() < end:
        waited = pool.refill()  # the clock stands still meanwhile
        start, end = start + waited, end + waited
        jobs = [
            (L, m[ix])
            for L in pool.pick(rng)
            for m in (L.mix(rng, a.printed),)
            for ix in batches(L.w[m], a.pixels, rng)
        ]
        if kept:
            pick = kept.mix(rng, a.printed, int(sum(len(ix) for _, ix in jobs) * a.keep / (1 - a.keep)))
            jobs += [(kept, pick[ix]) for ix in batches(kept.w[pick], a.pixels, rng)]
        if real:
            pick = real.mix(rng, a.printed, int(sum(len(ix) for _, ix in jobs) * a.real / (1 - a.real)))
            jobs += [(real, pick[ix]) for ix in batches(real.w[pick], a.pixels, rng)]
        for q in rng.permutation(len(jobs)):
            lines, ix = jobs[q]
            done = min(1, (time.monotonic() - start) / (end - start))
            lr = a.lr * min(1, (step + 1) / 400) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
            for g in optimiser.param_groups:
                g["lr"] = lr
            net.train()
            net.stem_bn.eval()  # Indra's own statistics stay as published
            x, w = lines.batch(ix, dev)
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                logits, frames = net(soften(x, w, a.aug), w)
            loss = ctc(logits, frames, *lines.labels(ix), doubtful=lines is real)
            optimiser.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                run.say("skipped a step: loss not finite")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimiser.step()
            step, seen = step + 1, seen + len(ix)
            losses.append(loss.detach())
            decay = min(0.9995, (step + 1) / (step + 50))
            with torch.no_grad():
                for u, v in zip(average.state_dict().values(), net.state_dict().values()):
                    u.lerp_(v, 1 - decay) if u.is_floating_point() else u.copy_(v)
            if step % a.every == 0:
                scores = measure(lr, torch.stack(losses).mean().item())
                losses, c = [], choose(scores)
                if c is not None and c < best:
                    best = c
                    save("best.pt", score=scores, step=step)
                save("last.pt", net=net.state_dict(), score=scores)
            if time.monotonic() > end:
                break
    save("final.pt")
    measure()
    run.finish()


if __name__ == "__main__":
    main()
