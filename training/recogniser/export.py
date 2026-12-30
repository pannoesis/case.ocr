"""A trained checkpoint as the ONNX file the reader loads, checked against the network it came from.

python -m training.recogniser.export runs/NAME/final.pt models/rec_ethiopic.onnx
"""

import os
import sys

import numpy as np
import onnxruntime as ort
import torch

from training.recogniser.model import Export, Rec

NAMES = ["ids", "conf", "lengths", "blank", "topv", "topi"]


def export(checkpoint, out):
    net = Rec()
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu")["ema"])
    net = Export(net).eval().requires_grad_(False)
    axes = {"x": {0: "B", 3: "W"}, "widths": {0: "B"}, "lengths": {0: "B"}}
    axes |= {n: {0: "B", 1: "T"} for n in NAMES if n != "lengths"}
    example = torch.rand(2, 1, 32, 640), torch.tensor([640, 500])
    torch.onnx.export(
        net,
        example,
        out,
        input_names=["x", "widths"],
        output_names=NAMES,
        opset_version=17,
        dynamo=False,
        dynamic_axes=axes,
    )
    return net


def check(net, path):
    """The file and the network must read the same letters, with the same confidence."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for B, W in ((1, 64), (5, 1200), (16, 480)):
        x, w = np.random.default_rng(B).random((B, 1, 32, W), np.float32), np.linspace(W // 2, W, B).astype(np.int64)
        a, b = (
            session.run(None, {"x": x, "widths": w}),
            [t.numpy() for t in net(torch.from_numpy(x), torch.from_numpy(w))],
        )
        keep = np.arange(a[0].shape[1])[None] < a[2][:, None]
        off = float(np.abs(a[1] - b[1])[keep].max())
        assert (a[0] == b[0])[keep].all() and off < 1e-3, ("the exported file differs", B, W, off)


if __name__ == "__main__":
    check(export(*sys.argv[1:3]), sys.argv[2])
    print(sys.argv[2], round(os.path.getsize(sys.argv[2]) / 1e6, 1), "MB, reads as the checkpoint does")
