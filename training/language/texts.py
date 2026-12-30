"""The model's reading matter, with everything that will be used for scoring taken out.

Fidel's train and test writers copied the same passages, broken into lines at different places: comparing whole
lines finds 48 shared lines, comparing runs of letters finds thousands. So a train line goes when any run of
RUN letters in it (spaces and signs apart) is in a test line or in a line kept for validation.
"""

import csv, hashlib, json, os, random, re, zlib

from training.config import DATA, TEXT as L

RUN = 18


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def bare(s):
    return re.sub(r"\W+", "", s)


def runs(s, k=RUN):
    s = bare(s)
    return {s[i : i + k] for i in range(len(s) - k + 1)} or {s}


def rows(split):
    with open(f"{DATA}/fidel/{split}_labels.csv", encoding="utf-8-sig") as f:
        return [(norm(x["line_text"]), x["type"], x["writer"]) for x in csv.DictReader(f)]


def bucket(s, n):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % n


def held_lines():
    """Train lines kept for validation: 700 to draw, and every real handwritten train line that has arrived."""
    p = f"{L}/held.json"
    if not os.path.exists(p):
        r = [t for t, k, _ in rows("train") if 12 < len(t) < 90]
        random.Random(5).shuffle(r)
        json.dump(r[:700], open(p, "w"), ensure_ascii=False)
    return json.load(open(p))


def writer_held(x):
    """The writers and pages build_real.py keeps out of the reader's training, by its own rule."""
    w = x["writer"].strip()
    w = w if w.lower() not in ("", "unknown") else "page " + x["image_filename"].split("/")[-1].rsplit("_line_", 1)[0]
    return x["type"].strip().lower() != "synthetic" and zlib.crc32(("held " + w).encode()) % 12 == 0


def held_writers():
    with open(f"{DATA}/fidel/train_labels.csv", encoding="utf-8-sig") as f:
        return [norm(x["line_text"]) for x in csv.DictReader(f) if writer_held(x)]


def real_held():
    p = f"{L}/real_held.json"
    return json.load(open(p)) if os.path.exists(p) else []


def fidel():
    no = set().union(
        *(runs(t) for t, *_ in rows("test")), *(runs(t) for t in held_lines() + real_held() + held_writers())
    )
    a = rows("train")
    b = [(t, k) for t, k, _ in a if not runs(t) & no]
    print("Fidel train lines", len(a), "kept", len(b), flush=True)
    return b, no


def held_name(w):
    return bucket(w, 5) == 0  # one name in five is never shown to the model as a name


def split_names(T, held):
    f = lambda a: [x for x in a if all(held_name(w) == held for w in x.split()[:1])]
    T.names, T.people, T.places = f(T.names), f(T.people), f(T.places)
    return T
