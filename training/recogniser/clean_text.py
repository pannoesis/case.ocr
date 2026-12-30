"""The sentences the drawings may write -> data/drawn/{fidel,wiki,web}.txt: nothing that shares a passage with a test line or a held-back writer's or page's.

A reader learns wording as well as shapes: on test lines whose passage it had seen, handwriting read 14.0% wrong against 19.0% on the rest,
while the published reader found both alike (66.7, 68.1).
"""

import csv, os, re, zlib
from training.config import DATA

N = 18
sq = lambda s: re.sub(r"\s+", "", s)
runs = lambda s: {s[i : i + N] for i in range(len(s) - N + 1)}
rows = lambda p: list(csv.DictReader(open(f"{DATA}/fidel/{p}_labels.csv", encoding="utf-8-sig")))


def held(x):  # build_real.py's rule, on the label file's columns
    w = (x["writer"] or "").strip()
    return (
        zlib.crc32(
            (
                "held "
                + (w if w.lower() not in ("", "unknown") else "page " + x["image_filename"].rsplit("_line_", 1)[0])
            ).encode()
        )
        % 12
        == 0
    )


if __name__ == "__main__":
    tr = rows("train")
    keep = [sq(x["line_text"]) for x in rows("test")] + [sq(x["line_text"]) for x in tr if held(x)]
    whole, part = set(keep), set().union(*map(runs, keep))
    ok = lambda t: len(sq(t)) > 3 and sq(t) not in whole and not runs(sq(t)) & part
    os.makedirs(f"{DATA}/drawn", exist_ok=True)
    for n, a in (
        ("fidel", [" ".join(x["line_text"].split()) for x in tr if not held(x)]),
        ("wiki", open(f"{DATA}/text/corpus_wiki.txt", encoding="utf-8")),
        ("web", open(f"{DATA}/text/corpus_web.txt", encoding="utf-8")),
    ):
        a = [t.strip() for t in a]
        b = [t for t in a if ok(t)]
        open(f"{DATA}/drawn/{n}.txt.new", "w", encoding="utf-8").write("\n".join(b) + "\n")
        os.replace(f"{DATA}/drawn/{n}.txt.new", f"{DATA}/drawn/{n}.txt")
        print(n, len(a), "lines,", len(b), "kept")
