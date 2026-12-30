"""Every real training line, clean, then every one again damaged, in one packed file that never needs twice its size in memory.

python -m training.recogniser.build_full OUT.npz WORKERS [limit=N]     px w y n s, and "clean": how many of the lines, from the first, are undamaged
"""

import multiprocessing as mp, os, sys, time
import numpy as np
from training.recogniser import real
from training.recogniser.build_real import AT, cut, spoil

if __name__ == "__main__":
    out, k = sys.argv[1], int(sys.argv[2])
    lim = next((int(a[6:]) for a in sys.argv if a.startswith("limit=")), None)
    X, buf, w, y, n, s, clean = [], [], [], [], [], [], 0

    def flush():
        if buf:
            X.append(np.concatenate(buf, 1))
            buf.clear()

    for f in (cut, spoil):
        t = time.time()
        with mp.Pool(k) as p:
            for a in p.imap(f, real.load("train", limit=lim), chunksize=32):
                if a is None or a[3]:
                    continue  # unusable, or a held-back writer's
                buf.append(a[0])
                w.append(a[0].shape[1])
                y.append(np.array([AT[c] for c in a[1]], np.int32))
                n.append(len(a[1]))
                s.append(0 if a[2] == "typed" else 4)
                if len(buf) == 4096:
                    flush()
                    print(f.__name__, len(w), round(time.time() - t), "s", flush=True)
        flush()
        clean = clean or len(w)
    px, o = np.empty((32, int(np.sum(w, dtype=np.int64))), np.uint8), 0
    while X:
        a = X.pop(0)
        px[:, o : o + a.shape[1]] = a
        o += a.shape[1]
        del a
    assert o == px.shape[1]
    np.savez_compressed(
        out + ".new.npz",
        px=px,
        w=np.array(w, np.int32),
        y=np.concatenate(y),
        n=np.array(n, np.int32),
        s=np.array(s, np.uint8),
        clean=clean,
    )
    os.replace(out + ".new.npz", out)
    print(
        clean,
        "clean,",
        len(w) - clean,
        "damaged,",
        s.count(0),
        "typed;",
        round(px.nbytes / 1e9, 2),
        "GB in memory,",
        round(os.path.getsize(out) / 1e9, 2),
        "on disk",
        flush=True,
    )
