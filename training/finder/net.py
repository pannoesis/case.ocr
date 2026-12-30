"""Indra's line finder (det.onnx) as a trainable PyTorch network.

  python -m training.finder.net weights           det.onnx -> FINDER/indra_det.pt
  python -m training.finder.net check             the same outputs as det.onnx on real page sizes, for both sizes of ours
  python -m training.finder.net export CK OUT     a checkpoint as an ONNX file, checked against the network

The published finder answers three pictures at half size: core of a line, distance to its top, distance to its foot.
It has NO picture channel, although Indra's code would use one. Ours has it as a fourth: the first three are untouched by it.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config import FINDER as D, MODELS as M

WEIGHTS = f"{D}/indra_det.pt"


def conv(a, b, k=1, s=1, g=1):
    return nn.Sequential(nn.Conv2d(a, b, k, s, k // 2, groups=g), nn.Hardswish())


class Down(nn.Module):
    def __init__(self, a, b, k):
        super().__init__()
        self.dw, self.pw = conv(a, a, k, 2, a), conv(a, b)

    def forward(self, x):
        return self.pw(self.dw(x))


class Res(nn.Module):
    def __init__(self, c, e, k):
        super().__init__()
        self.up, self.dw, self.down = conv(c, e), conv(e, e, k, 1, e), nn.Conv2d(e, c, 1)

    def forward(self, x):
        return x + self.down(self.dw(self.up(x)))


class Finder(nn.Module):
    """x: [B, 1, H, W], ink 0..1, sides a multiple of 32 -> [B, 4, H/2, W/2]: core, top, foot, picture."""

    def __init__(self, more=0):
        super().__init__()
        self.more = more
        self.stem = conv(1, 16, 3, 2)
        self.stages = nn.ModuleList(
            [
                nn.Sequential(Down(16, 24, 3), Res(24, 48, 3)),
                nn.Sequential(Down(24, 32, 3), Res(32, 64, 3), Res(32, 64, 3)),
                nn.Sequential(Down(32, 48, 5), Res(48, 96, 5), Res(48, 96, 5)),
                nn.Sequential(Down(48, 64, 5), Res(64, 128, 5), Res(64, 128, 5)),
            ]
        )
        self.lat = nn.ModuleList(conv(c, 24) for c in (24, 32, 48, 64))
        self.smooth, self.stem_lat = conv(24, 24, 3, 1, 24), conv(16, 4)
        self.head = nn.Sequential(conv(40, 24), conv(24, 24, 3, 1, 24), nn.Conv2d(24, 12, 1))
        self.pic = nn.Conv2d(24, 1, 1)
        nn.init.zeros_(self.pic.weight)
        nn.init.constant_(self.pic.bias, -6.0)  # a picture is large: a quarter of the size is enough
        self.extra = nn.ModuleList(
            nn.Sequential(*[Res(c, 4 * c, 5) for _ in range(more)]) for c in (32, 48, 64)
        )  # room to learn damage: these blocks add nothing until they are trained
        for q in self.extra:
            for b in q:
                nn.init.zeros_(b.down.weight)
                nn.init.zeros_(b.down.bias)
        self.scale = 1.0

    def forward(self, x):
        s = self.stem(x)
        c, v = [], s
        for i, m in enumerate(self.stages):
            v = m(v) if not i else self.extra[i - 1](m(v))
            c.append(v)
        p = self.lat[3](c[3])
        for i in (2, 1, 0):
            p = self.lat[i](c[i]) + F.interpolate(p, size=c[i].shape[2:], mode="nearest")
        z = self.head[:2](torch.cat([self.smooth(p), unshuffle(self.stem_lat(s))], 1))
        y = F.pixel_shuffle(self.head[2](z), 2)
        q = F.interpolate(self.pic(z), scale_factor=2.0, mode="nearest")
        return torch.cat([y[:, :1], F.softplus(y[:, 1:]) * self.scale, q], 1)


def unshuffle(x):
    b, c, h, w = x.shape
    return x.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, 4 * c, h // 2, w // 2)


def load(path=WEIGHTS, more=None):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    m = Finder(ck.get("more", 0) if more is None else more)
    m.scale = float(ck["scale"])
    lack = m.load_state_dict(ck.get("ema", ck.get("sd")), strict=False)
    assert not lack.unexpected_keys and all(k.startswith("extra.") for k in lack.missing_keys), lack
    return m


def weights():
    import onnx
    from onnx import numpy_helper as nh

    g = onnx.load(M + "/det.onnx").graph
    W = {i.name: nh.to_array(i) for i in g.initializer}
    C = {n.output[0]: nh.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
    got = [
        (
            W[n.input[1]],
            W[n.input[2]],
            [a.ints[0] for a in n.attribute if a.name == "strides"][0],
            [a.i for a in n.attribute if a.name == "group"][0],
        )
        for n in g.node
        if n.op_type == "Conv"
    ]
    m = Finder()
    order = [m.stem, *m.stages, m.lat[3], m.lat[2], m.lat[1], m.lat[0], m.smooth, m.stem_lat, m.head]
    own = [c for o in order for c in o.modules() if isinstance(c, nn.Conv2d)]
    assert len(own) == len(got), (len(own), len(got))
    for c, (w, b, s, k) in zip(own, got):
        assert tuple(c.weight.shape) == w.shape and c.stride[0] == s and c.groups == k, (c, w.shape, s, k)
        c.weight.data, c.bias.data = torch.from_numpy(w.copy()), torch.from_numpy(b.copy())
    mul = [n for n in g.node if n.op_type == "Mul"][0]
    scale = float(np.ravel(C[mul.input[1]])[0])
    os.makedirs(D, exist_ok=True)
    torch.save({"sd": m.state_dict(), "scale": scale}, WEIGHTS)
    print(len(got), "convolutions,", sum(w.size + b.size for w, b, *_ in got), "weights; distance scale", scale)


def session(path, threads=2):
    import onnxruntime as ort

    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads, o.enable_cpu_mem_arena = threads, 1, False
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def same(m, s, n):
    """The largest difference over random and page-like input."""
    r = np.random.default_rng(0)
    worst = [0.0, 0.0]
    for H, W in ((1024, 736), (640, 1024), (1536, 1088), (32, 64)):
        for x in (
            r.random((H, W), np.float32),
            (np.kron(r.random((H // 8, W // 16)) > 0.6, np.ones((8, 16))) * r.random((H, W))).astype(np.float32),
        ):
            with torch.no_grad():
                a = m(torch.from_numpy(x[None, None]))[0].numpy()
            b = s.run(None, {"x": x[None, None]})[0][0]
            assert a.shape[0] >= n and b.shape[0] == n and a.shape[1:] == b.shape[1:], (a.shape, b.shape)
            d = np.abs(a[:n] - b)
            worst = [max(worst[0], float(d[0].max())), max(worst[1], float(d[1:].max()))]
    return worst


def export(m, out):
    p = out + ".part"
    m = m.eval()
    torch.onnx.export(
        m,
        (torch.rand(1, 1, 64, 96),),
        p,
        input_names=["x"],
        output_names=["out"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={"x": {2: "H", 3: "W"}, "out": {2: "h", 3: "w"}},
    )
    w = same(m, session(p), 4)
    assert max(w) < 5e-3, w
    os.replace(p, out)
    return w


if __name__ == "__main__":
    torch.set_num_threads(2)
    k = sys.argv[1]
    if k == "weights":
        weights()
    if k == "check":
        for n in (0, 2):
            m = load(more=n).eval()
            print(
                n,
                "blocks more:",
                sum(p.numel() for p in m.parameters()),
                "weights; largest difference from det.onnx: core logit %.6f, distances %.6f px"
                % tuple(same(m, session(M + "/det.onnx"), 3)),
            )
    if k == "export":
        print(
            "largest difference after export: %.6f, %.6f" % tuple(export(load(sys.argv[2]), sys.argv[3])),
            os.path.getsize(sys.argv[3]),
            "bytes",
        )
