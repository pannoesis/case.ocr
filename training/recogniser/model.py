"""Indra's line recogniser (rec_world.onnx) as a trainable PyTorch network: 1.4 million parameters.

`Rec` is the published network, layer for layer. `load_onnx` fills it from the published weights, and `Export` gives the six
outputs the engine reads, so a trained copy goes back in as a drop-in ONNX file.

  python -m training.recogniser.model        checks both against each other (needs models/rec_world.onnx)
"""

import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SqueezeExcite(nn.Module):
    """Weighs the channels by what the whole line holds; padding does not count."""

    def __init__(self, channels, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Conv1d(channels, hidden, 1), nn.Conv1d(hidden, channels, 1)

    def forward(self, x, mask, n):
        mean = (x * mask).sum(2, keepdim=True) / n
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(mean))))


class Block(nn.Module):
    def __init__(self, width, expanded, hidden, kernel=9):
        super().__init__()
        self.dw = nn.Conv1d(width, width, kernel, padding=kernel // 2, groups=width)
        self.expand = nn.Conv1d(width, expanded, 1)
        self.se = SqueezeExcite(expanded, hidden)
        self.project = nn.Conv1d(expanded, width, 1)

    def forward(self, x, mask, n, drop=0.0):
        y = self.project(self.se(F.hardswish(self.expand(self.dw(x))), mask, n))
        if drop:
            y = F.dropout(y, drop, self.training)
        return (x + y) * mask


class Rec(nn.Module):
    """x: [B, 1, 32, W], ink 0..1; widths: [B], the pixels of each that are line -> logits [B, W/4, classes], frames [B]."""

    def __init__(self, classes=2936, width=128, expanded=256, hidden=64, blocks=10, drop=0.0):
        super().__init__()
        self.stem = nn.Conv2d(1, width, (32, 4), (32, 4))
        self.stem_bn = nn.BatchNorm1d(width)
        self.blocks = nn.ModuleList(Block(width, expanded, hidden) for _ in range(blocks))
        self.head = nn.Conv1d(width, classes, 1)
        self.drop = drop

    def forward(self, x, widths):
        x = self.stem(x[:, :, :32]).squeeze(2)
        frames = x.shape[2]
        lengths = torch.div(widths + 3, 4, rounding_mode="floor").clamp(max=frames)
        mask = (torch.arange(frames, device=x.device)[None] < lengths[:, None])[:, None].to(x.dtype)
        n = mask.sum(2, keepdim=True).clamp(min=1.0)
        x = F.hardswish(self.stem_bn(x)) * mask
        for block in self.blocks:
            x = block(x, mask, n, self.drop)
        return self.head(x).transpose(1, 2), lengths


class Export(nn.Module):
    """The network with the outputs the engine reads: ids, conf, lengths, blank, topv, topi."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, widths):
        y, lengths = self.net(x, widths)
        logp = F.log_softmax(y, -1)
        topv, topi = logp.topk(8, -1)
        return y.argmax(-1), logp.amax(-1).exp(), lengths, logp[..., 0], topv, topi


def load_onnx(path):
    """The published ONNX file as a PyTorch network."""
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(path).graph
    weights = {t.name: torch.from_numpy(numpy_helper.to_array(t).copy()) for t in graph.initializer}
    state = {k[4:]: v for k, v in weights.items() if k.startswith("rec.")}
    # The exporter folded each depthwise convolution with its BatchNorm and lost the name.
    depthwise = [n for n in graph.node if n.op_type == "Conv" and n.input[1].startswith("onnx::")]
    for i, n in enumerate(depthwise):
        assert f"blocks.{i}/dw" in n.output[0], n.output[0]
        state[f"blocks.{i}.dw.weight"], state[f"blocks.{i}.dw.bias"] = weights[n.input[1]], weights[n.input[2]]
    state["stem_bn.num_batches_tracked"] = torch.tensor(0)
    net = Rec(classes=state["head.weight"].shape[0], blocks=len(depthwise))
    net.load_state_dict(state, strict=True)
    return net.eval()


def vocab(meta_path, key="vocab_world"):
    """The characters the reader can write; class i + 1 is character i, class 0 is CTC's blank."""
    m = json.load(open(meta_path))[key]
    return (json.loads(m) if isinstance(m, str) else m)["chars"]


def greedy(ids):
    """CTC: repeats and blanks out."""
    return ids[(ids != 0) & np.concatenate(([True], ids[1:] != ids[:-1]))]


if __name__ == "__main__":
    import onnxruntime as ort

    from training.config import MODELS

    net = load_onnx(f"{MODELS}/rec_world.onnx")
    session = ort.InferenceSession(f"{MODELS}/rec_world.onnx", providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = (rng.random((6, 1, 32, 640), np.float32) * (rng.random((6, 1, 32, 640)) > 0.6)).astype(np.float32)
    widths = np.array([640, 600, 333, 121, 64, 7])
    published = session.run(None, {"x": x, "widths": widths})
    with torch.no_grad():
        ours = Export(net)(torch.from_numpy(x), torch.from_numpy(widths))
    for name, p, q in zip(("ids", "conf", "lengths", "blank", "topv"), published, ours):
        print(name, "largest difference", float(np.abs(p - q.numpy()).max()))
    print("parameters", sum(p.numel() for p in net.parameters()))
