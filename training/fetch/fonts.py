"""The 70 free Ethiopic typefaces the lines are drawn with -> DATA/fonts, one resumable file at a time (21 MB).

  python -m training.fetch.fonts

They come from https://github.com/geezorg/legally-free-geez-fonts; each keeps its own licence, named there by folder. Noto's Ethiopic
typefaces are taken from the system (Debian, Ubuntu: fonts-noto-core).
"""

import concurrent.futures
import os
import subprocess
import urllib.parse

from training.config import DATA

FROM = "https://raw.githubusercontent.com/geezorg/legally-free-geez-fonts/HEAD/"


def get(path):
    out = f"{DATA}/fonts/{path.split('/')[-1]}"
    if os.path.exists(out):
        return True
    command = ["curl", "-fsSL", "--retry", "8", "-C", "-", "-o", out + ".part", FROM + urllib.parse.quote(path)]
    if subprocess.run(command).returncode:
        print("not fetched:", path, flush=True)
        return False
    os.rename(out + ".part", out)
    return True


if __name__ == "__main__":
    with open(os.path.join(os.path.dirname(__file__), "fonts.txt")) as f:
        paths = [x.strip() for x in f if x.strip()]
    os.makedirs(f"{DATA}/fonts", exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        print(sum(pool.map(get, paths)), "of", len(paths), "typefaces are here")
