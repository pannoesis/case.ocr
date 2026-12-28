"""Helper: one paper as a file to take away.

make.py FOLDER KIND MARKS OUT      kind: txt md json docx xlsx pdf; marks 1: doubtful words are marked
"""

import json
import os
import sys

import fence
import limits
import say
from config import NICE


def gather(d):
    """(state, pages with their corrections). A page that is not read yet stands there saying so."""
    j = json.load(open(f"{d}/paper.json"))
    P = []
    for n in range(1, j["count"] + 1):
        try:
            p = json.load(open(f"{d}/page-{n}.json"))
        except FileNotFoundError:
            P.append(
                dict(
                    n=n,
                    status="waiting",
                    message="This page is not read yet.",
                    width=0,
                    height=0,
                    blocks=[],
                    words=0,
                    unsure=0,
                    unread=0,
                    sure=0,
                    fixed=0,
                )
            )
            continue
        try:
            f = json.load(open(f"{d}/fix-{n}.json"))
        except (FileNotFoundError, ValueError):
            f = {}
        P.append(say.fixed(p, f))
    return j, P


def sheet(j, p, standard=False):
    """The size of a page's paper in points: what the file says, else A4 or Letter when the shape fits, else its own shape on an A4 length;
    standard: then A4 as well, for a file that is worked on and printed."""
    q = (j.get("points") or [None] * p["n"])[p["n"] - 1] if len(j.get("points") or []) >= p["n"] else None
    w, h = p["width"] or 1, p["height"] or 1
    k = max(w, h) / min(w, h)
    if q and min(q) > 20:
        s, l = sorted(q)
        a = abs(l / s / k - 1) < 0.06
        s = s if a else l / k
    elif abs(k / (841.89 / 595.28) - 1) < 0.05 or not p["width"]:
        s, l = 595.28, 841.89
    elif abs(k / (792 / 612) - 1) < 0.02:
        s, l = 612.0, 792.0
    else:
        s, l = 595.28 if standard else 841.89 / k, 841.89
    return (l, s) if w > h else (s, l)


def main(d, kind, marks, out):
    j, P = gather(d)
    if kind in ("txt", "md", "json"):
        import out_text

        b = getattr(out_text, kind)(j, P, marks).encode()
    elif kind == "docx":
        import out_docx

        b = out_docx.docx(j, P, marks)
    elif kind == "xlsx":
        import out_xlsx

        b = out_xlsx.xlsx(j, P, marks)
    else:
        import out_pdf

        b = out_pdf.pdf(d, j, P, marks)
    with open(out, "wb") as f:
        f.write(b)


if __name__ == "__main__":
    o = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    limits.bound(3, NICE)
    fence.close([], [sys.argv[1]])
    try:
        main(sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4])
        a = dict(ok=True)
    except Exception as e:
        a = dict(log=limits.where(e))
    o.write(json.dumps(a) + "\n")
    o.flush()
