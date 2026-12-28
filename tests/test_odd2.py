"""Files that are unusual and must be read all the same."""

import io
from base import *

A = App("odd2", OCR_PAGES=5, OCR_WAITING=4, OCR_LOOK_TIME=20)
A.key = A.pair()


def pdf(*pages):
    import out_pdf

    o = out_pdf.Out()
    root, tree = o.room(), o.room()
    k = [o.add(f"<</Type/Page/Parent {tree} 0 R/MediaBox[0 0 {w} {h}]>>") for w, h in pages]
    o.add(f"<</Type/Pages/Count {len(k)}/Kids[{' '.join(f'{x} 0 R' for x in k)}]>>", tree)
    o.add(f"<</Type/Catalog/Pages {tree} 0 R>>", root)
    return o.done(root, root)


def t_odd_but_fine():
    from PIL import Image

    f = io.BytesIO()
    a, b = Image.new("RGB", (400, 300), "white"), Image.new("L", (300, 400), 200)
    a.save(f, "TIFF", save_all=True, append_images=[b, a])
    i = A.put("three.tif", f.getvalue())
    p = A.until(i)
    assert p["done"] == 3, p
    assert Image.open(io.BytesIO(A.ask("GET", f"/api/papers/{i}/picture/2").raw)).size == (300, 400)
    f = io.BytesIO()
    e = Image.Exif()
    e[0x112] = 6
    Image.new("RGB", (400, 300), "white").save(f, "JPEG", exif=e)
    i = A.put("turned.jpg", f.getvalue())
    A.until(i)
    assert Image.open(io.BytesIO(A.ask("GET", f"/api/papers/{i}/original/1").raw)).size == (300, 400)
    f = io.BytesIO()
    Image.new("RGB", (9000, 6000), "white").save(f, "JPEG", quality=30)
    i = A.put("large.jpg", f.getvalue())
    p = A.until(i)
    g = A.ask("GET", f"/api/papers/{i}/pages/1").json
    assert not p["error"] and g["width"] * g["height"] <= 40e6 and g["width"] > 7000, (p, g["width"])
    assert Image.open(io.BytesIO(A.ask("GET", f"/api/papers/{i}/picture/1").raw)).size[0] == 3000
    f = io.BytesIO()
    Image.new("RGBA", (400, 300), (0, 0, 0, 0)).save(f, "WEBP")
    i = A.put("clear.webp", f.getvalue())
    A.until(i)
    assert Image.open(io.BytesIO(A.ask("GET", f"/api/papers/{i}/picture/1").raw)).getpixel((5, 5))[0] > 250
    i = A.put("odd.pdf", pdf((14400, 14400), (1, 1), (300, 20)))
    p = A.until(i)
    assert p["done"] == 3 and not p["error"], p


def t_names():
    for n, w in (
        ("../../etc/passwd", ".. .. etc passwd"),
        ("a\r\nSet-Cookie: x=1", "a  Set-Cookie: x=1"),
        ("\u202egnp.exe", "gnp.exe"),
        ("", "Paper"),
        ("ክ" * 400, "ክ" * 180),
        ('"><img src=x>.png', '"><img src=x>.png'),
    ):
        i = A.put(n, png(60, 40))
        p = A.until(i)
        assert p["name"] == w, p["name"]
        h = A.ask("GET", f"/api/papers/{i}/export?as=txt").head
        assert h["Content-Disposition"].startswith("attachment") and not h["Set-Cookie"]
        A.ask("DELETE", f"/api/papers/{i}")


r = tests(globals())
A.end()
sys.exit(r)
