"""A paper as a PDF one can search: the picture of the page, and over it the words that were read, not drawn but there to be found,
marked and copied, each where it stands. A page that came as typed text in a PDF is kept as it came.

The font of the unseen words is made here: one letter, and a table that says which character each code is. So every script works.
"""

import io
import os
import zlib

from say import UNSURE, runs, signed, written, wrong

UP = 0.8  # how much of a word's height is above its line


def letter():
    """A font with one letter: a plain block as wide and high as a letter, for a reader that measures words by their ink. It is never drawn."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.ttGlyphPen import TTGlyphPen

    pen = TTGlyphPen(None)
    pen.moveTo((0, -200))
    pen.lineTo((0, 800))
    pen.lineTo((500, 800))
    pen.lineTo((500, -200))
    pen.closePath()
    block = pen.glyph()
    f = FontBuilder(1000, isTTF=True)
    f.setupGlyphOrder([".notdef", "a"])
    f.setupCharacterMap({0x20: "a"})
    f.setupGlyf({n: block for n in (".notdef", "a")})
    f.setupHorizontalMetrics({n: (500, 0) for n in (".notdef", "a")})
    f.setupHorizontalHeader(ascent=800, descent=-200)
    f.setupNameTable(
        dict(
            familyName="Unseen", styleName="Regular", uniqueFontIdentifier="Unseen", fullName="Unseen", psName="Unseen"
        )
    )
    f.setupOS2(sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200)
    f.setupPost()
    b = io.BytesIO()
    f.save(b)
    return b.getvalue()


class Out:
    """The parts of a PDF, numbered as they come."""

    def __init__(self):
        self.parts = []

    def room(self):
        self.parts.append(b"")
        return len(self.parts)

    def add(self, b, at=0):
        at = at or self.room()
        self.parts[at - 1] = b if isinstance(b, bytes) else b.encode("latin-1")
        return at

    def stream(self, b, head="", at=0, pack=True):
        b = zlib.compress(b, 6) if pack else b
        return self.add(
            f"<<{head}{'/Filter/FlateDecode' if pack else ''}/Length {len(b)}>>stream\n".encode("latin-1")
            + b
            + b"\nendstream",
            at,
        )

    def done(self, root, info):
        o = io.BytesIO()
        o.write(b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n")
        at = []
        for i, b in enumerate(self.parts, 1):
            at.append(o.tell())
            o.write(b"%d 0 obj\n" % i + b + b"\nendobj\n")
        x = o.tell()
        o.write(
            b"xref\n0 %d\n0000000000 65535 f \n" % (len(at) + 1)
            + b"".join(b"%010d 00000 n \n" % a for a in at)
            + b"trailer\n<</Size %d/Root %d 0 R/Info %d 0 R>>\nstartxref\n%d\n%%%%EOF\n" % (len(at) + 1, root, info, x)
        )
        return o.getvalue()


def words_hex(t):
    return "<" + ("\ufeff" + t).encode("utf-16-be").hex() + ">"


class Codes(dict):
    def of(self, t):
        return "<" + "".join(f"{self.setdefault(c, len(self) + 1):04x}" for c in t) + ">"


def made(d, P, sizes, title, marks):
    """The pages as pictures with their words."""
    from PIL import Image

    o, codes, kids = Out(), Codes(), []
    root, tree, font, info, glass = (o.room() for _ in range(5))
    num = lambda v: f"{v:.3f}".rstrip("0").rstrip(".")
    for p, (W, H) in zip(P, sizes):
        f = next((f for f in (f"{d}/seen-{p['n']}.jpg", f"{d}/given-{p['n']}.jpg") if os.path.exists(f)), None)
        img = None
        s = []
        notes = []
        if f:
            with Image.open(f) as im:
                w, h, grey = *im.size, im.mode == "L"
            img = o.stream(
                open(f, "rb").read(),
                f"/Type/XObject/Subtype/Image/Width {w}/Height {h}/ColorSpace/{'DeviceGray' if grey else 'DeviceRGB'}/BitsPerComponent 8/Filter/DCTDecode",
                pack=False,
            )
            s.append(f"q {num(W)} 0 0 {num(H)} 0 0 cm /P Do Q")
        if p["width"]:
            kx, ky = W / p["width"], H / p["height"]
            s.append("BT 3 Tr")
            for b in p["blocks"]:
                S = signed(b)
                for r in runs(b):
                    if (
                        marks and r["unread"] and not S
                    ):  # writing nobody could read: a dashed frame round it, as on the screen
                        q = [
                            r["box"][0] * kx - 1,
                            H - r["box"][3] * ky - 1,
                            r["box"][2] * kx + 1,
                            H - r["box"][1] * ky + 1,
                        ]
                        R = " ".join(map(num, q))
                        look = o.stream(
                            f".78 .16 .12 RG 1 w [3 2] 0 d {num(q[0] + 0.5)} {num(q[1] + 0.5)} {num(q[2] - q[0] - 1)} {num(q[3] - q[1] - 1)} re S".encode(),
                            f"/Type/XObject/Subtype/Form/BBox[{R}]",
                        )
                        notes.append(
                            o.add(
                                f"<</Type/Annot/Subtype/Square/Rect[{R}]/C[.78 .16 .12]/BS<</W 1/S/D/D[3 2]>>/F 4/Contents{words_hex('There is writing here that could not be read.')}/AP<</N {look} 0 R>>>>"
                            )
                        )
                    y0, y1 = r["box"][1], r["box"][3]
                    size = max(1.0, (y1 - y0) * ky)
                    y = H - y1 * ky + (1 - UP) * size
                    L = [(w, a) for w, a in zip(r["words"], r.get("at", [])) if w[0]]
                    if L:
                        s.append(f"/F {num(size)} Tf")
                    for i, (w, (a, z)) in enumerate(L):
                        z = max(z, a + 1)
                        nxt = L[i + 1][1][0] if i + 1 < len(L) else z + 0.2 * (y1 - y0)
                        for t, u, v in ((w[0], a, z), (" ", z, max(nxt, z + 0.5))):
                            s.append(
                                f"{num(100 * (v - u) * kx / (len(t) * 0.5 * size))} Tz 1 0 0 1 {num(u * kx)} {num(y)} Tm {codes.of(t)} Tj"
                            )
                        bad = wrong(r, i)
                        if marks and (bad or not S and len(w) < 3 and w[1] < UNSURE and written(w[0])):
                            q = [a * kx - 1, H - y1 * ky - 1, z * kx + 1, H - y0 * ky + 1]
                            R = " ".join(map(num, q))
                            look = o.stream(
                                f"/G gs 1 .85 .25 rg {num(q[0])} {num(q[1])} {num(q[2] - q[0])} {num(q[3] - q[1])} re f".encode(),
                                f"/Type/XObject/Subtype/Form/BBox[{R}]/Resources<</ExtGState<</G {glass} 0 R>>>>/Group<</S/Transparency>>",
                            )
                            notes.append(
                                o.add(
                                    f"<</Type/Annot/Subtype/Highlight/Rect[{R}]/QuadPoints[{num(q[0])} {num(q[3])} {num(q[2])} {num(q[3])} {num(q[0])} {num(q[1])} {num(q[2])} {num(q[1])}]/C[1 .85 .25]/F 4/Contents{words_hex(('This word was marked as wrong: ' if bad else 'The reader was not sure of this word: ') + w[0])}/AP<</N {look} 0 R>>>>"
                                )
                            )
            s.append("ET")
        c = o.stream("\n".join(s).encode())
        kids.append(
            o.add(
                f"<</Type/Page/Parent {tree} 0 R/MediaBox[0 0 {num(W)} {num(H)}]/Contents {c} 0 R/Resources<</Font<</F {font} 0 R>>{f'/XObject<</P {img} 0 R>>' if img else ''}>>{'/Annots[' + ' '.join(f'{n} 0 R' for n in notes) + ']' if notes else ''}>>"
            )
        )
    ttf = o.stream(b := letter(), f"/Length1 {len(b)}")
    desc = o.add(
        f"<</Type/FontDescriptor/FontName/Unseen/Flags 5/FontBBox[0 -200 500 800]/ItalicAngle 0/Ascent 800/Descent -200/CapHeight 800/StemV 80/FontFile2 {ttf} 0 R>>"
    )
    C = list(codes)
    gid = o.stream(b"\0\0" + b"\0\1" * len(C))
    say = lambda c: c.encode("utf-16-be").hex()
    L = [f"<{i:04x}> <{say(c)}>" for i, c in enumerate(C, 1)]
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo <</Registry (Adobe) /Ordering (UCS) /Supplement 0>> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<0000> <ffff>\nendcodespacerange\n"
        + "".join(
            f"{len(L[i : i + 100])} beginbfchar\n" + "\n".join(L[i : i + 100]) + "\nendbfchar\n"
            for i in range(0, len(L), 100)
        )
        + "endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend"
    )
    cid = o.add(
        f"<</Type/Font/Subtype/CIDFontType2/BaseFont/Unseen/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>/FontDescriptor {desc} 0 R/DW 500/CIDToGIDMap {gid} 0 R>>"
    )
    o.add(
        f"<</Type/Font/Subtype/Type0/BaseFont/Unseen/Encoding/Identity-H/DescendantFonts[{cid} 0 R]/ToUnicode {o.stream(cmap.encode())} 0 R>>",
        font,
    )
    o.add("<</Type/ExtGState/BM/Multiply/ca .6>>", glass)
    o.add(f"<</Type/Pages/Count {len(kids)}/Kids[{' '.join(f'{k} 0 R' for k in kids)}]>>", tree)
    o.add(f"<</Type/Catalog/Pages {tree} 0 R/Lang(am)>>", root)
    o.add(f"<</Title{words_hex(title)}>>", info)
    return o.done(root, info)


def pdf(d, j, P, marks):
    from make import sheet

    # As it came: a typed page that nobody corrected, and a page of a PDF that is not read or could not be.
    own = [
        j["kind"] == "pdf" and (bool(p.get("own_text")) and not p["fixed"] or p["status"] in ("waiting", "failed"))
        for p in P
    ]
    if own and all(own):
        return open(f"{d}/file", "rb").read()
    draw = lambda L: made(d, L, [sheet(j, p) for p in L], j["name"], marks)
    if any(own):
        import pypdfium2 as pdfium

        try:
            a, b, out = (
                pdfium.PdfDocument(f"{d}/file"),
                pdfium.PdfDocument(draw([p for p, o in zip(P, own) if not o])),
                pdfium.PdfDocument.new(),
            )
            k = 0
            for i, o in enumerate(own):
                if o:
                    out.import_pages(a, [i])
                else:
                    out.import_pages(b, [k])
                    k += 1
            f = io.BytesIO()
            out.save(f)
            return f.getvalue()
        except pdfium.PdfiumError:
            pass  # it will not be taken apart: then all of it as pictures
    return draw(P)
