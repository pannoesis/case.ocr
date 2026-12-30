"""Train the line finder for damaged Amharic pages, starting as Indra's own.

  python -m training.finder.train NAME --hours 2 [--workers 6] [--batch 12]
  The same command again goes on from runs/NAME/last.pt; --hours is the total. Ctrl-C or SIGTERM stops it cleanly.

Before it:  finder.sheets words N (for a few N, some from 100 up), finder.sheets words join, finder.sheets papers N,
            finder.net weights, finder.feed val          all with python -m training.

Damaged Amharic pages are taught from the truth. On clean pages Indra's own answer is the anchor: beside the truth on Amharic ones, instead
of it on pages in other languages. best.pt is chosen on the validation pages by what counts in use: published and new boxes merged.
"""

import argparse
import copy
import glob
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from training.config import FINDER, READER, ROOT
from training.finder.judge import add, judge
from training.finder.net import WEIGHTS, load
from training.record import Run

sys.path.insert(0, READER)
from merge import merge  # noqa: E402
from targets import strips  # noqa: E402

SHOWN = ("characters", "missed", "cut", "joined", "false_a_page")


def options():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--hours", type=float, default=1)
    a.add_argument("--more", type=int, default=2, help="blocks added at each of the three deeper sizes")
    a.add_argument("--start", default="", help="begin from another checkpoint than Indra's")
    a.add_argument("--lr", type=float, default=5e-4)
    a.add_argument("--wd", type=float, default=0.01)
    a.add_argument("--batch", type=int, default=12)
    a.add_argument("--anchor", type=float, default=1.0, help="how much Indra's own answer weighs on clean pages")
    a.add_argument("--workers", type=int, default=6, help="processes that draw pages")
    a.add_argument("--reuse", type=float, default=8, help="how often one page may be read, on average")
    a.add_argument("--pool", type=int, default=80, help="packs of eight pages in hand, 21 MB each")
    a.add_argument("--every", type=int, default=500)
    return a.parse_args()


class Validation:
    """Pages with faces, hands, languages and one kind of paper that training never has."""

    def __init__(self):
        z = np.load(f"{FINDER}/val.npz")
        x_at = np.concatenate(([0], np.cumsum(z["hw"].astype(np.int64).prod(1))))
        b_at = np.concatenate(([0], np.cumsum(z["n"])))
        px, pub, truth = z["px"], z["pub"], z["truth"]
        self.pages = [
            (px[x_at[i] : x_at[i + 1]].reshape(z["hw"][i]), pub[b_at[i] : b_at[i + 1]], json.loads(str(truth[i])))
            for i in range(len(z["n"]))
        ]

    @torch.no_grad()
    def score(self, net, dev):
        """Per cent of the characters inside a box, lines cut or joined, boxes on nothing: published, new and both merged."""
        sums, same, total = {}, 0, 0
        for x, pub, truth in self.pages:
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                y = net(torch.from_numpy(x[None, None]).to(dev).float() / 255)[0].float().cpu().numpy()
            new = strips(y)[0]
            kind = "other" if truth["other"] else "clean" if truth["what"] == "clean" else "damaged"
            both = merge(pub, new, [kind != "other"] * len(pub))[0]
            for who, boxes in (("published", pub), ("new", new), ("merged", both)):
                got = {**judge(truth["lines"], boxes, truth["marks"]), "pages": 1}
                sums[f"{kind}/{who}"] = add(sums.get(f"{kind}/{who}", {}), got)
            if kind != "damaged" and len(pub):
                total += len(pub)
                same += int((overlap(pub, new).max(1) > 0.6).sum()) if len(new) else 0
        out = {}
        for k, o in sums.items():
            n = max(1, o["lines"])
            out[k] = {
                "characters": round(100 * o["covered"] / max(1, o["chars"]), 3),
                "missed": round(100 * o["missed"] / n, 2),
                "cut": round(100 * o["cut"] / n, 2),
                "joined": round(100 * (o["joined"] + o["two rows"]) / n, 2),
                "false_a_page": round(o["false"] / o["pages"], 3),
            }
        out["as_published_on_clean"] = round(100 * same / max(1, total), 2)
        return out


def overlap(a, b):
    """Intersection over union of every box of a with every box of b."""
    both = np.clip(
        np.minimum(a[:, None, 2:4], b[None, :, 2:4]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None
    ).prod(2)
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return both / (area(a)[:, None] + area(b)[None] - both)


def choose(s):
    """One figure, less is better: characters still lost after merging, and a price on what new boxes cost:
    ink that is no line, two lines in one, a line in pieces."""
    merged, new, published = s["damaged/merged"], s["damaged/new"], s["damaged/published"]
    clean = s.get("clean/merged", merged)
    return round(
        100
        - merged["characters"]
        + 0.5 * (100 - clean["characters"])
        + 0.5 * max(0, merged["false_a_page"] - published["false_a_page"])
        + 0.1 * new["joined"]
        + 0.05 * new["cut"]
        + 0.02 * (100 - s["as_published_on_clean"]),
        4,
    )


class Pages:
    """Pages drawn beside the training by feed.py, each read `reuse` times on average."""

    def __init__(self, name, workers, reuse, pool, log):
        self.folder = f"{'/dev/shm' if os.path.isdir('/dev/shm') else FINDER}/case-ocr-finder-{name}"
        self.reuse, self.most, self.packs, self.made, self.read = reuse, pool, [], 0, 0
        os.makedirs(self.folder, exist_ok=True)
        for f in glob.glob(f"{self.folder}/.*.npz"):
            os.remove(f)
        self.maker = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "training.finder.feed",
                "serve",
                self.folder,
                str(workers),
                str(int(time.time()) % 100000),
            ],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1"},
            cwd=ROOT,
            stdout=open(log, "a"),
            stderr=subprocess.STDOUT,
        )

    def refill(self, stop):
        """New packs in, the oldest out. Waits when every page in hand has been read often enough."""
        while not stop:
            for f in sorted(glob.glob(f"{self.folder}/*.npz"))[:4]:
                with np.load(f) as q:
                    self.packs.append({k: q[k] for k in q.files})
                self.made += len(self.packs[-1]["x"])
                os.remove(f)
            del self.packs[: max(0, len(self.packs) - self.most)]
            if len(self.packs) >= 3 and self.read < self.reuse * self.made:
                return
            if self.maker.poll() is not None:
                raise SystemExit("the page maker ended; its log is beside this run's")
            time.sleep(0.2)

    def batch(self, n, rng, dev):
        rows = [(self.packs[p], rng.integers(len(self.packs[p]["x"]))) for p in rng.integers(len(self.packs), size=n)]
        b = {k: torch.from_numpy(np.stack([q[k][i] for q, i in rows])).to(dev) for k in rows[0][0]}
        self.read += n
        return {k: v if k == "kind" else v.float() for k, v in b.items()}

    def close(self):
        self.maker.terminate()
        self.maker.wait()
        time.sleep(4)  # a worker may still be on its last pack
        shutil.rmtree(self.folder, ignore_errors=True)


def soften(x, clean):
    """More variety for nothing, on the card: contrast, brightness, tone, grain, a little blur. Clean pages get little of it."""
    u = lambda lo, hi: torch.rand(len(x), 1, 1, 1, device=x.device) * (hi - lo) + lo
    k = torch.where(clean.view(-1, 1, 1, 1), 0.25, 1.0)
    x = x.clamp(0, 1) ** torch.exp(u(-0.5, 0.5) * k)
    x = x * (1 + u(-0.4, 0.3) * k) + u(0, 0.15) * k
    x = x + torch.randn_like(x) * u(0, 0.09) * k
    blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    return torch.lerp(x, blurred, u(-0.6, 1).clamp(min=0) * k).clamp(0, 1)


def losses(y, b, indra, anchor):
    """The core of a line as a mask, its two distances as a share of the line's height, a picture as a mask at a small weight."""
    bce = lambda logit, aim: F.binary_cross_entropy_with_logits(logit, aim, reduction="none")
    off = lambda d, e, on: ((d - e).abs().sum(1) / e.sum(1).clamp(min=4) * on).sum() / on.sum().clamp(min=1)
    core, weight, kind = b["core"], b["weight"] / 50, b["kind"].view(-1, 1, 1)
    other, clean = kind == 2, kind == 1
    theirs, sure = indra[:, 0].sigmoid(), indra[:, 0] > 0
    aim = torch.where(other, theirs, core)
    weight = torch.where(other, (b["pw"] > 0).float(), weight)
    p = y[:, 0].sigmoid()
    m = weight * (0.25 + (p.detach() - aim).abs())  # what is not yet right counts for more
    out = {"core": (bce(y[:, 0], aim) * m).sum() / m.sum().clamp(min=1)}
    out["mask"] = 1 - 2 * (weight * p * aim).sum() / ((weight * (p + aim)).sum() + 1)
    dist = torch.where(other[:, None], indra[:, 1:3], b["dist"])
    out["edges"] = off(y[:, 1:3], dist, torch.where(other, sure.float(), core * weight))
    out["picture"] = 0.2 * (bce(y[:, 3], b["pic"]) * b["pw"] * ~other).mean()
    # On a clean page Indra is right wherever the truth agrees, and where the truth is silent.
    keep = clean * ((sure == (core > 0.5)) | (weight == 0)) * b["pw"]
    out["anchor"] = anchor * (
        (bce(y[:, 0], theirs) * keep).sum() / keep.sum().clamp(min=1)
        + 0.5 * off(y[:, 1:3], indra[:, 1:3], (keep * sure).float())
    )
    return out


def main():
    a = options()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    rng, stop = np.random.default_rng(1), []
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.append(1))
    run = Run(a.name, vars(a))
    indra = load().to(dev).eval().requires_grad_(False)
    net = load(a.start or WEIGHTS, a.more).to(dev)
    average = copy.deepcopy(net).eval().requires_grad_(False)
    optimiser = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    step, used, best, sums, last = 0, 0.0, 1e9, [], f"{run.dir}/last.pt"
    if os.path.exists(last):
        ck = torch.load(last, weights_only=True, map_location=dev)
        assert ck["more"] == a.more, "the run in this folder has another size"
        net.load_state_dict(ck["net"])
        average.load_state_dict(ck["ema"])
        optimiser.load_state_dict(ck["opt"])
        step, used, best = ck["step"], ck["used"], ck["best"]
    pages, validation = Pages(a.name, a.workers, a.reuse, a.pool, f"{run.dir}/feed.log"), Validation()
    start = time.time() - used * 60
    end = start + a.hours * 3600

    def save(name, **more):
        state = {"ema": average.state_dict(), "more": a.more, "scale": net.scale, "step": step, **more}
        torch.save(state, f"{run.dir}/.{name}")
        os.replace(f"{run.dir}/.{name}", f"{run.dir}/{name}")

    def measure():
        nonlocal best, sums
        s, minutes = validation.score(average, dev), (time.time() - start) / 60
        c, loss = choose(s), {k: torch.stack([q[k] for q in sums]).mean().item() for k in (sums[0] if sums else {})}
        flat = {f"{k}/{q}": s[k][q] for k in s if isinstance(s[k], dict) for q in SHOWN}
        run.figures(
            step,
            {**flat, "as_published_on_clean": s["as_published_on_clean"], "choose": c, **loss, "pages": pages.read},
        )
        run.say(
            f"{minutes:.1f} min step {step} choose {c} loss", {k: round(v, 4) for k, v in loss.items()}, json.dumps(s)
        )
        if c < best:  # the beginning is measured too, so nothing worse than it is ever called best
            best = c
            save("best.pt", choose=c)
        save("last.pt", net=net.state_dict(), opt=optimiser.state_dict(), used=minutes, best=best)
        sums = []

    try:
        measure()
        while time.time() < end and not stop:
            pages.refill(stop)
            if stop:
                break
            done = min(1, (time.time() - start) / (end - start))
            for g in optimiser.param_groups:
                g["lr"] = a.lr * min(1, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * done)))
            b = pages.batch(a.batch, rng, dev)
            page = b["x"][:, None] / 255
            net.train()
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                y = net(soften(page, b["kind"] > 0))
                with torch.no_grad():
                    t = indra(page)  # Indra's answer is to the page as it was, not to the softened one
            parts = losses(y.float(), b, t.float(), a.anchor)
            loss = sum(parts.values())
            optimiser.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                run.say("skipped a step: loss not finite")
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimiser.step()
            step += 1
            sums.append({k: v.detach() for k, v in parts.items()})
            decay = min(0.999, (step + 1) / (step + 20))
            with torch.no_grad():
                for u, v in zip(average.state_dict().values(), net.state_dict().values()):
                    u.lerp_(v, 1 - decay) if u.is_floating_point() else u.copy_(v)
            if step % a.every == 0:
                measure()
        if sums:
            measure()
    finally:
        pages.close()
        run.finish()


if __name__ == "__main__":
    main()
