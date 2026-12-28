"""Files that are broken, hostile, huge or nothing we know."""

import io, struct, zlib
from base import *

A = App("odd", OCR_FILE=3 << 20, OCR_PAGES=5, OCR_WAITING=4, OCR_LOOK_TIME=20)
A.key = A.pair()


def said(name, data, words, **k):
    i = A.put(name, data)
    p = A.until(i, **k)
    assert words in p["error"], (name, p)
    g = A.ask("GET", f"/api/papers/{i}/pages/1")
    assert g.code in (409, 404) and A.ask("GET", f"/api/papers/{i}/export?as=txt").code == 409
    A.ask("DELETE", f"/api/papers/{i}")


def bomb(w, h):
    c = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    z = zlib.compressobj(9)
    row = bytes(1 + w // 8)
    d = b"".join(z.compress(row * 1000) for _ in range(h // 1000)) + z.flush()
    return (
        b"\x89PNG\r\n\x1a\n"
        + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 1, 0, 0, 0, 0))
        + c(b"IDAT", d)
        + c(b"IEND", b"")
    )


def pdf(*pages):
    import out_pdf

    o = out_pdf.Out()
    root, tree = o.room(), o.room()
    k = [o.add(f"<</Type/Page/Parent {tree} 0 R/MediaBox[0 0 {w} {h}]>>") for w, h in pages]
    o.add(f"<</Type/Pages/Count {len(k)}/Kids[{' '.join(f'{x} 0 R' for x in k)}]>>", tree)
    o.add(f"<</Type/Catalog/Pages {tree} 0 R>>", root)
    return o.done(root, root)


def t_not_a_paper():
    said("a.png", b"hello there, this is text", "not a picture or a PDF")
    said("a.pdf", b"PK\3\4" + b"\0" * 500, "not a picture or a PDF")
    said("evil.jpg", b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 9 9\n", "not a picture or a PDF")
    said("a.svg", b"<svg xmlns='http://www.w3.org/2000/svg'/>", "not a picture or a PDF")


def t_broken():
    p = png(900, 700, ".jpg")
    said("half.jpg", p[: len(p) // 3], "damaged")
    said("half.png", png()[:300], "damaged")
    said("no.pdf", b"%PDF-1.7\nnothing", "damaged")
    said("no.heic", b"\0\0\0\x18ftypheic" + b"\0" * 200, "HEIC", seconds=50)


def t_bombs():
    b = bomb(60000, 60000)
    assert len(b) < 1 << 20
    said("bomb.png", b, "too large")
    said("big.png", bomb(12000, 12000), "too large")


def t_empty_and_too_many():
    assert A.ask("POST", "/api/papers?name=e", b"").json["error"] == "This file is empty."
    a = A.ask("POST", "/api/papers?name=e", b"x" * (3 << 20) + b"y")
    assert a.code == 413 and "3 MB" in a.json["error"]
    said("long.pdf", pdf(*[(300, 300)] * 6), "This PDF has 6 pages. 5 is the most")
    L = [A.ask("POST", "/api/papers?name=e", png(336)) for _ in range(9)]
    assert L[0].code == 200 and L[-1].code == 429 and "waiting" in L[-1].json["error"]
    for a in L:
        if a.code == 200:
            A.until(a.json["id"])
            A.ask("DELETE", f"/api/papers/{a.json['id']}")


r = tests(globals())
A.end()
sys.exit(r)
