"""The searchable PDF and the typed one, read back with pdfium and measured: every word is found where it stands."""

from base import *
import numpy as np


def blank(*pages):
    import out_pdf

    o = out_pdf.Out()
    root, tree = o.room(), o.room()
    k = [o.add(f"<</Type/Page/Parent {tree} 0 R/MediaBox[0 0 {w} {h}]>>") for w, h in pages]
    o.add(f"<</Type/Pages/Count {len(k)}/Kids[{' '.join(f'{x} 0 R' for x in k)}]>>", tree)
    o.add(f"<</Type/Catalog/Pages {tree} 0 R>>", root)
    return o.done(root, root)


def words_of(d):
    import make as m, say

    return [
        (w[0], a, r["box"], p)
        for p in m.gather(d)[1]
        for b in p["blocks"]
        for r in say.runs(b)
        for w, a in zip(r["words"], r.get("at", []))
        if w[0]
    ]


def where(f, d, off=0.01):
    """Every word is looked for among the letters of the PDF, one by one with their places; one of the places found must be its own."""
    import pypdfium2 as pdfium, pypdfium2.raw as c

    D = pdfium.PdfDocument(f)
    bad = []
    n = 0
    L = {}
    for w, (a, z), (_, y0, _, y1), p in words_of(d):
        g = D[p["n"] - 1]
        W, H = g.get_size()
        k, l = W / p["width"], H / p["height"]
        if p["n"] not in L:
            t = g.get_textpage()
            L[p["n"]] = (
                t,
                "".join(
                    chr(u) if (u := c.FPDFText_GetUnicode(t, i)) and u < 0xD800 else "\1"
                    for i in range(t.count_chars())
                ),
            )
        t, s = L[p["n"]]
        q = w.rstrip("-") or w
        at = s.find(q)
        hit = False
        n += 1  # a dash at the end of a line is given back as another sign
        while at >= 0 and not hit:
            B = [t.get_charbox(at + i) for i in range(len(q))]
            hit = (
                abs(min(b[0] for b in B) - a * k) < off * W
                and (w[-1] == "-" or abs(max(b[2] for b in B) - z * k) < off * W)
                and abs(H - max(b[3] for b in B) - y0 * l) < off * H
                and abs(H - min(b[1] for b in B) - y1 * l) < off * H
            )
            at = s.find(q, at + 1)
        if not hit:
            bad.append(w)
    return n, bad


def t_every_word_where_it_stands():
    n = b = 0
    for f in sorted(REAL.glob("*.json")):
        if "-text" in f.stem:
            continue
        d = folder(f.stem)
        q = where(make(d, "pdf"), d)
        n += q[0]
        b += len(q[1])
        print("     ", f.stem, q[0], "words, not found in place:", q[1])
    assert n > 900 and b == 0, (n, b)


def t_doubtful_words_are_marked():
    import pypdfium2 as pdfium, pypdfium2.raw as c

    d = folder("bank-0")
    m = lambda marks: c.FPDFPage_GetAnnotCount(pdfium.PdfDocument(make(d, "pdf", marks))[0])
    p = json.load(open(d / "page-1.json"))
    assert p["unread"] == 3 and m(True) == p["unsure"] + p["unread"] and m(False) == 0, (
        m(True),
        p["unsure"],
        p["unread"],
    )
    A = pdfium.PdfDocument(make(d, "pdf"))[0]
    K = [c.FPDFAnnot_GetSubtype(c.FPDFPage_GetAnnot(A, i)) for i in range(c.FPDFPage_GetAnnotCount(A))]
    assert K.count(c.FPDF_ANNOT_SQUARE) == 3 and K.count(c.FPDF_ANNOT_HIGHLIGHT) == p["unsure"], (
        K
    )  # what nobody read has a frame


def t_the_picture_is_untouched_and_nothing_is_drawn_over():
    import pypdfium2 as pdfium, numpy as np, cv2

    d = folder("table-0")
    g = pdfium.PdfDocument(make(d, "pdf", False))[0]
    W, H = g.get_size()
    assert abs(W - 595.28) < 0.1 and abs(H - 841.89) < 0.1
    a = g.render(scale=1).to_numpy()[..., :3].astype(int)
    b = cv2.resize(cv2.imread(str(d / "seen-1.jpg")), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA).astype(
        int
    )
    assert abs(a - b).mean() < 6, abs(a - b).mean()


def t_corrected_words_are_found():
    d = folder("ticks", fixes={1: {"0.0": {"text": "የልጆች ሐኪም ቤት"}}})
    n, bad = where(make(d, "pdf"), d)
    assert not bad and "የልጆች" in [w[0] for w in words_of(d)], bad


def t_a_typed_pdf_keeps_its_pages():
    src = REAL / "en_am-text.pdf"
    d = folder("en_am-text", "pdf", original=src)
    p = json.load(open(d / "page-1.json"))
    assert p["own_text"] and make(d, "pdf").read_bytes() == src.read_bytes()


def t_words_on_a_dotted_line_stand_on_their_own_ink():
    """The dashes under handwriting are not writing. Counted as ink they drew the words to the right, and a person was shown the wrong word to check."""
    import cv2, places

    im = np.full((60, 520, 3), 205, np.uint8)
    ink = [(12, 110), (130, 190), (225, 300)]
    for a, z in ink:
        for x in range(a, z, 14):
            cv2.rectangle(im, (x, 12), (min(z, x + 9), 40), (40, 40, 40), -1)
    for x in range(4, 516, 11):
        cv2.rectangle(im, (x, 44), (x + 6, 46), (50, 50, 50), -1)
    r = dict(words=[["ደሳለኝ", 0.9], ["ሉሲ", 0.6], ["ሀጎስ", 0.6]], text="ደሳለኝ ሉሲ ሀጎስ", box=[4, 8, 516, 50])
    places.find(dict(blocks=[dict(type="text", runs=[r])]), im)
    assert all(abs(p[0] - q[0]) <= 4 and abs(p[1] - q[1]) <= 8 for p, q in zip(r["at"], ink)), r["at"]
    q = json.load(open(REAL / "table-0.json"))[0]
    places.find(q, cv2.imread(str(REAL / "table-0-1.jpg")))
    import say

    r = next(r for b in q["blocks"] for r in say.runs(b) if r["text"].startswith("ደሳለኝ"))
    w = r["box"][2] - r["box"][0]
    assert r["at"][2][1] < r["box"][0] + 0.65 * w, (r["box"], r["at"])  # the line goes on to the right of the name
    im[:] = 205
    cv2.putText(im, "SPECIMEN -", (10, 40), 0, 1.1, (40, 40, 40), 2)
    cv2.putText(im, "NO", (300, 40), 0, 1.1, (40, 40, 40), 2)
    r = dict(words=[["SPECIMEN", 0.9], ["-", 0.9], ["NO", 0.9]], text="SPECIMEN - NO", box=[6, 8, 350, 46])
    places.find(dict(blocks=[dict(type="text", runs=[r])]), im)
    assert abs(r["at"][1][0] - 179) <= 3 and abs(r["at"][1][1] - 192) <= 3, r["at"]  # one dash is a word, not a line


def t_a_typed_pdf_with_scans_between():
    import pypdfium2 as pdfium, cv2

    src = REAL / "en_am-text.pdf"
    d = folder("en_am-text", "pdf")
    a = pdfium.PdfDocument.new()
    a.import_pages(pdfium.PdfDocument(src))
    a.new_page(400, 300)
    a.save(d / "file")
    typed = a[0].get_textpage().get_text_range()
    q = json.load(open(REAL / "receipt-0.json"))[0]
    q["n"] = 2
    import places

    places.find(q, cv2.imread(str(REAL / "receipt-0-1.jpg")))
    json.dump(q, open(d / "page-2.json", "w"))
    shutil.copy(REAL / "receipt-0-1.jpg", d / "seen-2.jpg")
    j = json.load(open(d / "paper.json"))
    j.update(count=2, points=[[595, 842], [400, 269]])
    json.dump(j, open(d / "paper.json", "w"))
    o = pdfium.PdfDocument(make(d, "pdf"))
    assert (
        len(o) == 2
        and o[0].get_textpage().get_text_range() == typed
        and "Cash Receipt Voucher" in o[1].get_textpage().get_text_range()
        and [round(v) for v in o[1].get_size()] == [400, 269]
    ), o[1].get_size()


def t_other_readers_agree():
    for f in ("table-0", "receipt-0"):
        o = make(folder(f), "pdf")
        r = subprocess.run(["pdftotext", str(o), "-"], capture_output=True, text=True)
        m = subprocess.run(["mutool", "draw", "-q", "-F", "txt", str(o)], capture_output=True, text=True)
        assert not r.stderr and not m.stderr.replace("warning: ICC support is not available", "").strip(), (
            r.stderr,
            m.stderr,
        )
        assert all(
            w in r.stdout and w in m.stdout
            for w in (("68,160.00", "ራዲያተር") if f == "table-0" else ("Receipt", "የገንዘብ"))
        )


if __name__ == "__main__":
    r = tests(globals())
    sys.exit(r)
