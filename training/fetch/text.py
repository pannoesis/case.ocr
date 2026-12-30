"""The two bodies of Amharic text -> TEXT/amwiki.xml.bz2 and TEXT/web_text.txt (about 20 MB to fetch).

  python -m training.fetch.text

Amharic Wikipedia (CC BY-SA 4.0): the newest dump, so not the very lines of our 1 December 2026 one.
FineWeb-2 (ODC-By 1.0), amh_Ethi, its test part: the parquet's text column, one paragraph a line.
"""

import os
import subprocess

import pyarrow.parquet as pq

from training.config import TEXT

WIKI = "https://dumps.wikimedia.org/amwiki/latest/amwiki-latest-pages-articles.xml.bz2"
WEB = "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/amh_Ethi/test/000_00000.parquet"


def get(url, out):
    if not os.path.exists(out):
        subprocess.run(["curl", "-fL", "--retry", "8", "-C", "-", "-o", out + ".part", url], check=True)
        os.rename(out + ".part", out)


if __name__ == "__main__":
    os.makedirs(TEXT, exist_ok=True)
    get(WIKI, f"{TEXT}/amwiki.xml.bz2")
    get(WEB, f"{TEXT}/web.parquet")
    with open(f"{TEXT}/web_text.txt", "w", encoding="utf-8") as f:
        for batch in pq.ParquetFile(f"{TEXT}/web.parquet").iter_batches(500, columns=["text"]):
            for t in batch["text"].to_pylist():
                f.write(t.replace("\r", "\n") + "\n")
