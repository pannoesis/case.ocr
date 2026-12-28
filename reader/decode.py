"""Read an Ethiopic line with the letter model: the reader's log-probabilities in, text and a confidence per letter out.

  d = Decoder()                       lm_ethiopic.npz and lm_ethiopic.json beside this file
  text, conf = d(logp)                logp [steps, 2936], log-softmax of the reader, cut to the line's own length
  text, conf = d.top(blank, topv, topi)   the same from the ONNX file's outputs
  text, conf = d.letters(ids, steps, ...) confidence alone, for a caller that ran the engine's beam_search itself

The search is Indra's own (indra_ocr/lm.py, used as it is). lm_ethiopic.npz is in the engine's format, so the Python
and Go engines can run it with "alpha", "beta" and "gate" from the json and no other change. Three things to know:
- it has no view on which Latin letter or digit stands in a code or an amount, nor on which Ge'ez numeral (lm_make.fair),
  so a chassis number or an article number is left as the reader saw it; fair.py checks this;
- letters the reader gives under 0.3% are never tried, so what it is sure of stays;
- confidence is the chance that the letter is right, fitted on validation lines (conf.py), not the reader's own peak.
"""

import json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from indra_ocr.lm import NgramLM, beam_search

odds = lambda p: math.log(max(1e-4, min(1 - 1e-4, p)) / (1 - max(1e-4, min(1 - 1e-4, p))))


class Decoder:
    def __init__(self, folder=HERE, chars=None):
        self.p = json.load(open(f"{folder}/lm_ethiopic.json"))
        self.lm = NgramLM(f"{folder}/lm_ethiopic.npz")
        self.chars = [""] + list(chars or self.p["chars"])

    def __call__(self, logp):
        logp = np.asarray(logp, np.float32)
        i = np.argpartition(-logp, 8, 1)[:, :8]
        v = np.take_along_axis(logp, i, 1)
        o = np.argsort(-v, 1)
        return self.top(logp[:, 0], np.take_along_axis(v, o, 1), np.take_along_axis(i, o, 1))

    def top(self, blank, topv, topi):
        if not len(blank):
            return "", []
        ids, _, c, _ = self.path(blank, topv, topi)
        out = []
        for q, u in zip((self.chars[i] for i in ids), c):  # single spaces, none at the ends
            if q != " " or (out and out[-1][0] != " "):
                out.append((q, u))
        if out and out[-1][0] == " ":
            out.pop()
        return "".join(q for q, _ in out), [round(u, 3) for _, u in out]

    def path(self, blank, topv, topi):
        """The letters by number, the step each stands on, how likely each is right, and the reader's own certainty of the line."""
        s = topi[:, 0]
        k = (s != 0) & np.concatenate(([True], s[1:] != s[:-1]))
        p = self.p
        sure = float(np.exp(topv[k, 0]).mean()) if k.any() else 0.0
        ids, steps = (
            (s[k].tolist(), np.nonzero(k)[0].tolist())
            if sure >= p["gate"]
            else beam_search(blank, topv, topi, self.lm, p["alpha"], p["beta"], p["beam"], cand_floor=p["floor"])
        )
        return ids, steps, self.letters(ids, steps, topv, topi, sure), sure

    def letters(self, ids, steps, topv, topi, sure):
        """How likely each letter is right, from the reader's peak for it, the whole line's, and how well it fits its neighbours."""
        lm, w = self.lm, self.p["confidence"]
        bits = lm.bits
        cut = (1 << bits * (lm.order - 1)) - 1
        h, q = 0, []
        for c in ids:
            q.append(h << bits | c + 1)
            h = q[-1] & cut
        lp = lm.logp_keys(q) + [0.0] * 3 if q else []
        out = []
        for z, (c, u) in enumerate(zip(ids, steps)):
            a, b = max(0, u - 1), max(u + 1, steps[z + 1] if z + 1 < len(steps) else len(topv))
            hit = topi[a:b] == c
            peak = float(np.exp(topv[a:b][hit].max())) if hit.any() else 0.0
            x = (
                w[0]
                + w[1] * odds(peak)
                + w[2] * odds(sure)
                + w[3] * max(-8.0, lp[z])
                + w[4] * max(-8.0, sum(lp[z + 1 : z + 4]) / 3)
            )
            out.append(1 / (1 + math.exp(-x)))
        return out


if __name__ == "__main__":  # decode.py READ.npz: outputs kept by read.py, first lines
    import time

    z = np.load(sys.argv[1])
    o = np.concatenate(([0], np.cumsum(z["n"])))
    d = Decoder()
    t0 = time.time()
    n = min(len(z["n"]), 200)
    for i in range(n):
        t, c = d.top(*(z[k][o[i] : o[i + 1]] for k in ("blank", "topv", "topi")))
        if i < 6:
            print(str(z["t"][i]))
            print(t)
            print("  least sure:", " ".join(f"{a}{b:.2f}" for a, b in sorted(zip(t, c), key=lambda y: y[1])[:5]))
    print(round((time.time() - t0) / n * 1000, 1), "ms a line")
