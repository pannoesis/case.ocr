"""Fetch only the wanted lines of the Fidel dataset, straight out of the remote zip.

The archives are 13.5 GB. A zip has its index at the end and every member can be
read alone, so this reads the index, fetches the handwritten and typed members in
byte ranges, shrinks each to 128 px high grey in memory, and appends it to a shard.
Resumable: a member already in the shard's index is not fetched again.

  python -m training.fetch.fidel index test                       one split's zip index and labels
  python -m training.fetch.fidel get test handwritten 4 1500      1,500 test lines over 4 connections (0: all)

Ranges are taken in one fixed random order, so a part of the download is a fair
sample of the writers and a later run only adds to it.
"""

import concurrent.futures as cf
import csv
import io
import json
import os
import random
import struct
import sys
import threading
import time
import urllib.parse
import zipfile
import zlib

import cv2
import numpy as np
import requests
import urllib3

from training.config import DATA

OUT = f"{DATA}/fidel"
URL = "https://huggingface.co/datasets/upanzi/fidel-dataset/resolve/main/"
CSV = {"test": 4230057, "train": 24829472}
SIZE = {"test": 2214808228, "train": 11342310997}
H, CHUNK = 128, 1 << 20  # at 64 the words themselves were under 30 px and blurred: 2-3 points more errors


SEEN, HOLD, NET = {}, threading.Lock(), threading.local()


def place(url, fresh=False):
    """Where the hub sends us for this file: asked once, then used by every connection until it expires."""
    with HOLD:
        u, t = SEEN.get(url, ("", 0))
        if not u or time.time() - t > (20 if fresh else 1500):
            r = requests.head(url, allow_redirects=False, timeout=40, headers={"User-Agent": "python-requests"})
            r.raise_for_status()
            u = r.headers.get("Location") or url
            SEEN[url] = (urllib.parse.urljoin(url, u), time.time())
        return SEEN[url][0]


def fetch(url, a=None, b=None, tries=60):
    """Bytes a..b. The line drops most connections, so what a connection did bring is kept and the rest asked for again."""
    got, bad, err = b"", 0, None
    while bad < tries:
        try:
            s = NET.__dict__.setdefault("s", requests.Session())
            h = {"User-Agent": "python-requests", "Accept-Encoding": "identity"}
            if a is not None:
                h["Range"] = f"bytes={a + len(got)}-{b}"
            with s.get(place(url, bad % 4 == 3), headers=h, stream=True, timeout=(12, 20)) as r:
                r.raise_for_status()
                if a is not None and r.status_code != 206:
                    raise OSError("the whole file came, not a part")
                if a is None:
                    got = b""
                for c in r.iter_content(8192):
                    got += c
            if a is None or len(got) == b - a + 1:
                return got
        except (OSError, requests.RequestException, urllib3.exceptions.HTTPError) as e:
            err = e
        n = len(got)
        bad = bad + 1 if n == getattr(NET, "n", -1) else 0
        NET.n = n  # only a try that brings nothing counts
        time.sleep(min(20, 0.5 * 2 ** min(bad, 6)))
    raise RuntimeError(f"gave up on {url} {a}-{b}: {err}")


def pieces(url, a, b, step=1 << 19):
    """Bytes a..b, half a megabyte at a time: a dropped connection costs one piece."""
    os.makedirs(f"{OUT}/pieces", exist_ok=True)

    def one(s):
        p = f"{OUT}/pieces/{url.split('/')[-1]}.{s}-{min(b, s + step - 1)}"
        if not os.path.exists(p):
            with open(p + ".part", "wb") as f:
                f.write(fetch(url, s, min(b, s + step - 1)))
            os.rename(p + ".part", p)
        return open(p, "rb").read()

    with cf.ThreadPoolExecutor(16) as ex:
        return b"".join(ex.map(one, range(a, b + 1, step)))


class Tail(io.RawIOBase):
    """The remote file, of which only the end was downloaded: enough for zipfile's index."""

    def __init__(self, size, tail):
        self.size, self.tail, self.p = size, tail, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.p

    def seek(self, o, w=0):
        self.p = o if w == 0 else self.p + o if w == 1 else self.size + o
        return self.p

    def read(self, n=-1):
        s = self.p - (self.size - len(self.tail))
        if s < 0:
            raise EOFError(f"index starts before the tail, at {self.p}")
        d = self.tail[s:] if n < 0 else self.tail[s : s + n]
        self.p += len(d)
        return d


def index(split):
    p = f"{OUT}/{split}.index.json"
    if os.path.exists(p):
        return
    url, size, n = f"{URL}{split}-clean.zip", SIZE[split], (2 if split == "test" else 12) << 20
    while True:
        try:
            z = zipfile.ZipFile(Tail(size, pieces(url, size - n, size - 1)))
            break
        except EOFError:
            n *= 3
    m = [(i.filename, i.header_offset, i.compress_size, i.compress_type) for i in z.infolist() if not i.is_dir()]
    json.dump(m, open(p, "w"))
    print(split, len(m), "members, index", n >> 20, "MB", flush=True)


def labels(split):
    p = f"{OUT}/{split}_labels.csv"
    if not os.path.exists(p):
        open(p + ".part", "wb").write(pieces(f"{URL}{split}_labels.csv", 0, CSV[split] - 1))
        os.rename(p + ".part", p)
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def member(buf, off):
    """One member out of `buf`, whose local header starts at `off`."""
    sig, _, _, method, _, _, _, csize, _, nl, xl = struct.unpack("<IHHHHHIIIHH", buf[off : off + 30])
    assert sig == 0x04034B50, "not a zip member"
    return method, off + 30 + nl + xl


def get(split, kind, workers, limit):
    want = {r["image_filename"].split("/")[-1]: r for r in labels(split) if r["type"].strip().lower() == kind}
    m = sorted(json.load(open(f"{OUT}/{split}.index.json")), key=lambda x: x[1])
    ends = [x[1] for x in m[1:]] + [m[-1][1] + m[-1][2] + 4096]
    shard, idx = f"{OUT}/{split}.bin", f"{OUT}/{split}.jsonl"
    done = {json.loads(x)["f"] for x in open(idx)} if os.path.exists(idx) else set()
    todo = [(f.split("/")[-1], o, c, e) for (f, o, c, _), e in zip(m, ends) if f.split("/")[-1] in want]
    jobs, cur = [], []
    for t in todo:
        if cur and (t[3] - cur[0][1] > CHUNK or t[1] - cur[-1][3] > 200_000 or t[1] < cur[-1][1]):
            jobs.append(cur)
            cur = []
        cur.append(t)
    if cur:
        jobs.append(cur)
    random.Random(7).shuffle(jobs)
    if limit:
        n = 0
        for k, j in enumerate(jobs):
            n += len(j)
            if n >= limit:
                jobs = jobs[: k + 1]
                break
    jobs = [j for j in jobs if any(t[0] not in done for t in j)]
    todo = [t for j in jobs for t in j]
    size = sum(j[-1][3] - j[0][1] for j in jobs)
    print(
        split,
        len(want),
        "wanted,",
        len(done),
        "here,",
        len(todo),
        "to fetch,",
        len(jobs),
        "ranges,",
        round(size / 1e9, 2),
        "GB",
        flush=True,
    )
    lock, out, ix = threading.Lock(), open(shard, "ab"), open(idx, "a")
    st = {"n": 0, "b": 0, "bad": 0, "t": time.time(), "p": time.time()}

    def job(j):
        a = j[0][1]
        buf = fetch(f"{URL}{split}-clean.zip", a, min(j[-1][3], SIZE[split]) - 1)
        rows = []
        for f, o, c, _ in j:
            if f in done:
                continue
            try:
                method, s = member(buf, o - a)
                raw = buf[s : s + c]
                raw = zlib.decompress(raw, -15) if method == 8 else raw
                g = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
                h, w = g.shape
                if h > H:
                    g = cv2.resize(g, (max(8, round(w * H / h)), H), interpolation=cv2.INTER_AREA)
                rows.append((f, h, w, cv2.imencode(".png", g, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tobytes()))
            except Exception as e:
                rows.append((f, 0, 0, b""))
                print("bad", f, repr(e)[:120], flush=True)
        with lock:
            for f, h, w, d in rows:
                r = want[f]
                p = out.tell()
                out.write(d)
                ix.write(
                    json.dumps(
                        {
                            "f": f,
                            "o": p,
                            "n": len(d),
                            "h": h,
                            "w": w,
                            "t": r["line_text"],
                            "k": r["type"].strip().lower(),
                            "w_id": (r.get("writer") or "").strip(),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            out.flush()
            ix.flush()
            st["n"] += len(rows)
            st["b"] += len(buf)
            st["bad"] += sum(not r[3] for r in rows)
            if time.time() - st["p"] > 60:
                st["p"] = time.time()
                s = time.time() - st["t"]
                print(
                    f"{split} {st['n']}/{len(todo)} lines {st['b'] / 1e9:.2f} GB {st['b'] / s / 1e6:.2f} MB/s left {(size - st['b']) / max(1, st['b']) * s / 60:.0f} min",
                    flush=True,
                )

    with cf.ThreadPoolExecutor(workers) as ex:
        for f in cf.as_completed([ex.submit(job, j) for j in jobs]):
            if f.exception():
                print("range failed", repr(f.exception())[:200], flush=True)
    print(split, "finished", st, flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "labels":
        print(len(labels(sys.argv[2])), "labels")
    elif sys.argv[1] == "index":
        import collections

        s = sys.argv[2]
        with cf.ThreadPoolExecutor(2) as ex:
            list(ex.map(lambda f: f(s), (labels, index)))
        r = labels(s)
        print(s, collections.Counter(x["type"] for x in r), "writers", len({x.get("writer") for x in r}), r[0])
    else:
        get(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
