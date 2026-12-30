"""The start of all training: Indra's published reader as a PyTorch checkpoint.

python -m training.recogniser.weights          models/rec_world.onnx + meta.json -> data/training/indra_world.pt
"""

import os

import torch

from training.config import META, MODELS, START
from training.recogniser.model import load_onnx, vocab

if __name__ == "__main__":
    if os.path.exists(START):
        raise SystemExit(f"{START} is already there")
    os.makedirs(os.path.dirname(START), exist_ok=True)
    torch.save({"sd": load_onnx(f"{MODELS}/rec_world.onnx").state_dict(), "chars": vocab(META)}, START)
    print(START)
