"""Helper: the reader, loaded once. One page at a time.

read.py CODE MODELS       asks on stdin {folder, page}; answers on stdout, a line of JSON each
"""

import json
import os
import re
import sys
import time

import fence
import limits
import places
import settle
from config import KEEP, NICE, THREADS
from look import write


def kind(message):
    """What kind of error stopped the reader. Only a bare name right after its own words counts: what follows may be a paper's."""
    m = re.match(r"This page could not be read \(([A-Za-z]{1,40}):", message)
    return m[1] if m else "of an unknown kind"


def main(code, models, ask, say):
    sys.path.insert(0, code)
    fence.close(
        [code, *fence.models(models)], [KEEP / "papers"]
    )  # before any thread starts: only later ones are inside
    t = time.time()
    import cv2
    import doc

    cv2.setNumThreads(THREADS)
    e = doc.Engine(models, THREADS)
    e.load()
    n = e.now()
    limits.more(4)
    say(
        ready=True,
        name=n["name"],
        id=n["id"],
        made=n["made"],
        note=n["note"],
        seconds=round(time.time() - t, 1),
        memory=limits.memory(),
    )
    for line in ask:
        q = json.loads(line)
        d, i = q["folder"], q["page"]
        t = time.time()
        try:
            f = f"{d}/less" if os.path.exists(f"{d}/less") else f"{d}/file"
            got = next(iter(e.pages(f, True, only=i)), None)
            if got is None:
                say(failed="This page could not be found in the file.")
                continue
            p, im = got
            log = None
            if p["status"] == "failed":
                log = kind(p["message"])
                p["message"] = (
                    p["message"].split(" (")[0].rstrip(".") + "."
                )  # what went wrong inside is for the log, by kind alone
            if p["width"]:
                im = settle.settle(p, im)
                places.find(p, im)
            p["reader"] = {k: (p.get("reader") or e.name)[k] for k in ("name", "id")}
            with open(f"{d}/page-{i}.new", "w") as o:
                json.dump(p, o, ensure_ascii=False)
            write(d, f"seen-{i}.jpg", im)
            os.replace(f"{d}/page-{i}.new", f"{d}/page-{i}.json")  # the picture first: a page that is there is whole
            say(
                page={k: p[k] for k in ("status", "words", "unsure", "unread")} | dict(own=bool(p.get("own_text"))),
                log=log,
                reader={k: e.name[k] for k in ("name", "id")},
                seconds=round(time.time() - t, 1),
                memory=limits.memory(),
            )
            del p, im, got
        except FileNotFoundError:
            say(gone=True)  # deleted while it was read
        except MemoryError:
            say(failed="This page is too large to read.")
        except Exception as x:
            if type(x).__name__ == "Refused":
                say(refused=str(x))
            else:
                say(failed="This page could not be read.", log=limits.where(x))


if __name__ == "__main__":
    out = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    ask = os.fdopen(os.dup(0), "r")
    os.dup2(os.open(os.devnull, os.O_RDONLY), 0)

    def say(**k):
        out.write(json.dumps(k, ensure_ascii=False) + "\n")
        out.flush()

    limits.bound(0, NICE)
    try:
        main(sys.argv[1], sys.argv[2], ask, say)
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    except Exception as e:
        say(broken=f"{type(e).__name__}: {e}"[:300], log=limits.where(e))  # it did not load: no paper is involved
