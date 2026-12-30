"""A checkpoint on every test file there is (DATA/eval_*.npz), with no letter model: characters wrong in 100.

python -m training.recogniser.score runs/NAME/final.pt|published
"""

import glob
import os
import sys

import torch

from training.config import DATA, START
from training.recogniser.lines import Lines, error_rates, read
from training.recogniser.model import Rec

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    published = torch.load(START, weights_only=True)
    ours = sys.argv[1] != "published"
    net = Rec()
    net.load_state_dict(
        torch.load(sys.argv[1], weights_only=True, map_location="cpu")["ema"] if ours else published["sd"]
    )
    net = net.to(dev).eval()
    for f in sorted(glob.glob(f"{DATA}/eval_*.npz")):
        lines = Lines(f)
        for kind, (cer, bare) in error_rates(read(net, lines, [""] + published["chars"], dev), lines).items():
            print(f"{os.path.basename(f)[5:-4]:12} {kind:14} {cer:6.2f} %   without spaces {bare:6.2f} %")
