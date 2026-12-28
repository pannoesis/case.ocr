"""A paper as a Word file that can be worked on: real headings, paragraphs and tables, fields as content controls, boxes that tick.

Written part by part, nothing installed. Fidel is set in Ebrima, which every Windows since 8.1 has with Ethiopic in it; where it is
missing the file names others to take instead. Latin letters and figures are Arial, or a machine without Ebrima takes any font for them.
"""

import io
import re
import zipfile
from xml.sax.saxutils import escape, quoteattr

from make import sheet
from say import box, lines, note, question, words

FONT, LATIN = "Ebrima", "Arial"
NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:w14="http://schemas.microsoft.com/office/word/2010/wordml" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" mc:Ignorable="w14"'
X = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
bad = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff\ud800-\udfff]")
DARK, SOFT = "1A1A1A", "6B6B6B"


def r(t, kind="", bold=False, soft=False, size=0):
    p = (
        ("<w:b/><w:bCs/>" if bold else "")
        + (f'<w:color w:val="{SOFT}"/>' if soft or kind == "unread" else "")
        + (f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>' if size else "")
        + ('<w:highlight w:val="yellow"/>' if kind == "unsure" else "")
        + ('<w:shd w:val="clear" w:color="auto" w:fill="F4B6B0"/>' if kind == "wrong" else "")
    )
    return f'<w:r>{f"<w:rPr>{p}</w:rPr>" if p else ""}<w:t xml:space="preserve">{escape(bad.sub("", t))}</w:t></w:r>'


def said(rs, marks, **k):
    """Words of one kind in one run, so that Word does not see every word apart."""
    out, was, kind = [], [], None
    for w, q in words(rs, marks):
        q = "" if q == "fixed" else q
        if was and q != kind:
            out.append(r(" ".join(was), kind, **k))
            out.append(r(" ", **k))
            was = []
        was.append(w)
        kind = q
    return "".join(out) + (r(" ".join(was), kind, **k) if was else "")


def para(x, style="", at="", more=""):
    p = (f'<w:pStyle w:val="{style}"/>' if style else "") + more + (f'<w:jc w:val="{at}"/>' if at else "")
    return f"<w:p>{f'<w:pPr>{p}</w:pPr>' if p else ''}{x}</w:p>"


class Ids:
    n = 100

    def next(self):
        self.n += 1
        return self.n


def control(x, title, ids, empty=False):
    """An answer as a field one can tab to and type in."""
    t = quoteattr(bad.sub("", title)[:60] or "Answer")
    return f'<w:sdt><w:sdtPr><w:alias w:val={t}/><w:id w:val="{ids.next()}"/>{"<w:showingPlcHdr/>" if empty else ""}</w:sdtPr><w:sdtContent>{x}</w:sdtContent></w:sdt>'


def tick(o, ids):
    """A box that ticks when it is clicked. One the reader could not tell is empty, with a question mark on yellow."""
    on = bool(o["on"])
    b = f'<w:sdt><w:sdtPr><w:id w:val="{ids.next()}"/><w14:checkbox><w14:checked w14:val="{int(on)}"/><w14:checkedState w14:val="2612" w14:font="MS Gothic"/><w14:uncheckedState w14:val="2610" w14:font="MS Gothic"/></w14:checkbox></w:sdtPr><w:sdtContent><w:r><w:rPr><w:rFonts w:ascii="MS Gothic" w:eastAsia="MS Gothic" w:hAnsi="MS Gothic" w:cs="MS Gothic" w:hint="eastAsia"/></w:rPr><w:t>{"☒" if on else "☐"}</w:t></w:r></w:sdtContent></w:sdt>'
    return b + (r("?", "unsure") if o["on"] is None else "") + r(" ")


def place(b, p):
    """Where a line stood on the paper: the middle, the right, or as usual."""
    x0, _, x1, _ = box(b)
    W = p["width"] or 1
    if x1 - x0 < 0.7 * W and abs((x0 + x1) / 2 - W / 2) < 0.05 * W and x0 > 0.12 * W:
        return "center"
    return "right" if x0 > 0.55 * W and x1 > 0.8 * W else ""


def table(b, marks, wide, ids):
    n, H = max(1, b["n_cols"]), b["n_rows"]
    at = [0.0] * (n + 1)
    at[n] = 1.0
    x0, x1 = box(b)[0], box(b)[2]
    L = {}
    for c in b["cells"]:  # columns as wide as their writing asks, no less than a share
        if c["cols"] == 1:
            L.setdefault(c["col"], []).append(
                max((len(" ".join(w for w, _ in words(l, marks))) for l in lines(c)), default=0)
            )
    k = [min(40, max([4, *sorted(L.get(i, [4]))[-3:]])) for i in range(n)]
    s = [int(wide * v / sum(k)) for v in k]
    own = {}
    for c in b["cells"]:
        for i in range(c["rows"]):
            for q in range(c["cols"]):
                own[c["row"] + i, c["col"] + q] = (c, i, q)
    t = [
        f'<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="{sum(s)}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:tblLook w:val="0420" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" w:noHBand="0" w:noVBand="1"/></w:tblPr><w:tblGrid>'
        + "".join(f'<w:gridCol w:w="{v}"/>' for v in s)
        + "</w:tblGrid>"
    ]
    for y in range(H):
        t.append(f"<w:tr><w:trPr><w:cantSplit/>{'<w:tblHeader/>' if y == 0 and H > 2 else ''}</w:trPr>")
        x = 0
        while x < n:
            c, i, q = own.get((y, x), (None, 0, 0))
            w = 1 if c is None else max(1, min(c["cols"] - q, n - x))
            body = (
                "".join(para(said(l, marks, bold=y == 0 and H > 1), "Cell") for l in lines(c))
                if c and not i and not q
                else ""
            )
            t.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{sum(s[x : x + w])}" w:type="dxa"/>{f'<w:gridSpan w:val="{w}"/>' if w > 1 else ""}{("<w:vMerge/>" if i else '<w:vMerge w:val="restart"/>') if c and c["rows"] > 1 else ""}</w:tcPr>{body or para("", "Cell")}</w:tc>'
            )
            x += w
        t.append("</w:tr>")
    return "".join(t) + "</w:tbl>" + para("", "Gap")


def fields(F, marks, wide, ids):
    """Questions one under the other: the label left, the answer right, on a line to write on."""
    a = int(wide * 0.4)
    t = [
        f'<w:tbl><w:tblPr><w:tblStyle w:val="Form"/><w:tblW w:w="{wide}" w:type="dxa"/><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid><w:gridCol w:w="{a}"/><w:gridCol w:w="{wide - a}"/></w:tblGrid>'
    ]
    for b in F:
        q = question(b)
        title = " ".join(w for w, _ in words(q, False))
        n = note(b)
        body = r(n, soft=True) if n else said(b["answer"], marks)
        x = control(body or r(" "), title, ids, bool(n)) if body or not b["options"] else ""
        for o in b["options"]:
            x += (r("   ") if x else "") + tick(o, ids) + said(o["runs"], marks)
        cell = lambda w, y: f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/></w:tcPr>{y}</w:tc>'
        t.append(
            f"<w:tr><w:trPr><w:cantSplit/></w:trPr>{cell(a, para(said(q, marks), 'Label'))}{cell(wide - a, para(x, 'Cell'))}</w:tr>"
        )
    return "".join(t) + "</w:tbl>" + para("", "Gap")


def docx(j, P, marks):
    out, ids = [], Ids()
    doubt = marks and any(p["unsure"] or p.get("wrong") for p in P)
    tw = lambda v: int(round(v * 20))
    for i, p in enumerate(P):
        w, h = map(tw, sheet(j, p, True))
        if min(w, h) < 7000:
            w, h = (
                (16838, 11906) if w > h else (11906, 16838)
            )  # a card or a slip is put on a whole sheet: Word pages are for printing
        w, h = min(w, 31000), min(h, 31000)
        m = 1000
        wide = w - 2 * m
        F = []
        body = []
        if p["message"]:
            body.append(para(r(p["message"], soft=True)))
        first = True

        def flush():
            if F:
                body.append(fields(F, marks, wide, ids))
                F.clear()

        for b in p["blocks"]:
            k = b["type"]
            if k == "field":
                F.append(b)
                continue
            flush()
            if k == "table":
                body.append(table(b, marks, wide, ids) if b["n_rows"] and b["cells"] else "")
            elif k == "picture":
                body.append(para(r("[picture]", soft=True), at=place(b, p)))
            elif k == "heading":
                body.append(para(said(b["runs"], marks), "Heading1" if first else "Heading2", place(b, p)))
                first = False
            elif k == "margin":
                body.append(para(said(b["runs"], marks, soft=True), at=place(b, p)))
            else:
                body.append(para(said(b["runs"], marks), "Item" if k == "item" else "", place(b, p)))
        flush()
        sect = f'<w:sectPr>{'<w:footerReference w:type="default" r:id="rId4"/>' if doubt else ""}<w:type w:val="nextPage"/><w:pgSz w:w="{w}" w:h="{h}"{' w:orient="landscape"' if w > h else ""}/><w:pgMar w:top="{m}" w:right="{m}" w:bottom="{m}" w:left="{m}" w:header="500" w:footer="450" w:gutter="0"/></w:sectPr>'
        out += body
        out.append(para("", more="", style="Gap").replace("</w:pPr>", sect + "</w:pPr>") if i < len(P) - 1 else sect)
    f = io.BytesIO()
    z = zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED)
    ct = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pk = "http://schemas.openxmlformats.org/package/2006"
    face = f'<w:rFonts w:ascii="{LATIN}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>'
    st = lambda i, name, ppr="", rpr="", based="Normal", nxt="": (
        f'<w:style w:type="paragraph" w:styleId="{i}"><w:name w:val="{name}"/><w:basedOn w:val="{based}"/>{f'<w:next w:val="{nxt}"/>' if nxt else ""}<w:qFormat/>{f"<w:pPr>{ppr}</w:pPr>" if ppr else ""}{f"<w:rPr>{rpr}</w:rPr>" if rpr else ""}</w:style>'
    )
    edge = lambda names, c, s=4: "".join(f'<w:{n} w:val="single" w:sz="{s}" w:space="0" w:color="{c}"/>' for n in names)
    pad = '<w:tblCellMar><w:top w:w="50" w:type="dxa"/><w:left w:w="90" w:type="dxa"/><w:bottom w:w="50" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar>'
    styles = (
        f'{X}<w:styles {NS}><w:docDefaults><w:rPrDefault><w:rPr>{face}<w:color w:val="{DARK}"/><w:sz w:val="21"/><w:szCs w:val="21"/><w:lang w:val="am-ET" w:eastAsia="am-ET" w:bidi="ar-SA"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="100" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
        + st(
            "Heading1",
            "heading 1",
            '<w:keepNext/><w:spacing w:before="60" w:after="60"/><w:outlineLvl w:val="0"/>',
            '<w:b/><w:bCs/><w:sz w:val="30"/><w:szCs w:val="30"/>',
            nxt="Normal",
        )
        + st(
            "Heading2",
            "heading 2",
            '<w:keepNext/><w:spacing w:before="60" w:after="60"/><w:outlineLvl w:val="1"/>',
            '<w:b/><w:bCs/><w:sz w:val="24"/><w:szCs w:val="24"/>',
            nxt="Normal",
        )
        + st("Item", "Item", '<w:ind w:left="360" w:hanging="360"/>')
        + st("Cell", "Cell", '<w:spacing w:after="0" w:line="252" w:lineRule="auto"/>')
        + st("Label", "Label", "", f'<w:color w:val="{SOFT}"/>', "Cell")
        + st("Gap", "Gap", '<w:spacing w:after="0" w:line="160" w:lineRule="exact"/>', '<w:sz w:val="8"/>')
        + f'<w:style w:type="table" w:default="1" w:styleId="TableNormal"><w:name w:val="Normal Table"/><w:tblPr><w:tblInd w:w="0" w:type="dxa"/>{pad}</w:tblPr></w:style><w:style w:type="table" w:styleId="Grid"><w:name w:val="Paper table"/><w:basedOn w:val="TableNormal"/><w:tblPr><w:tblBorders>{edge(("top", "left", "bottom", "right", "insideH", "insideV"), "A6A6A6")}</w:tblBorders>{pad}</w:tblPr></w:style>'
        + f'<w:style w:type="table" w:styleId="Form"><w:name w:val="Paper fields"/><w:basedOn w:val="TableNormal"/><w:tblPr><w:tblBorders>{edge(("bottom", "insideH"), "D4D4D4")}</w:tblBorders>{pad}</w:tblPr></w:style></w:styles>'
    )
    z.writestr(
        "[Content_Types].xml",
        f'{X}<Types xmlns="{pk}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="{ct}.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="{ct}.styles+xml"/><Override PartName="/word/fontTable.xml" ContentType="{ct}.fontTable+xml"/><Override PartName="/word/settings.xml" ContentType="{ct}.settings+xml"/><Override PartName="/word/footer1.xml" ContentType="{ct}.footer+xml"/><Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>',
    )
    z.writestr(
        "_rels/.rels",
        f'{X}<Relationships xmlns="{pk}/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="word/document.xml"/><Relationship Id="rId2" Type="{pk}/relationships/metadata/core-properties" Target="docProps/core.xml"/></Relationships>',
    )
    z.writestr(
        "docProps/core.xml",
        f'{X}<cp:coreProperties xmlns:cp="{pk}/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>{escape(bad.sub("", j["name"]))}</dc:title></cp:coreProperties>',
    )
    z.writestr(
        "word/_rels/document.xml.rels",
        f'{X}<Relationships xmlns="{pk}/relationships">'
        + "".join(
            f'<Relationship Id="rId{i}" Type="{rel}/{t}" Target="{f_}"/>'
            for i, t, f_ in (
                (1, "styles", "styles.xml"),
                (2, "fontTable", "fontTable.xml"),
                (3, "settings", "settings.xml"),
                (4, "footer", "footer1.xml"),
            )
        )
        + "</Relationships>",
    )
    z.writestr(
        "word/fontTable.xml",
        f'{X}<w:fonts {NS}><w:font w:name="{FONT}"><w:altName w:val="Nyala"/><w:charset w:val="00"/><w:family w:val="auto"/><w:pitch w:val="variable"/></w:font><w:font w:name="Noto Sans Ethiopic"><w:altName w:val="Kefa"/><w:charset w:val="00"/><w:family w:val="swiss"/><w:pitch w:val="variable"/></w:font></w:fonts>',
    )
    z.writestr(
        "word/settings.xml",
        f'{X}<w:settings {NS}><w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat></w:settings>',
    )
    z.writestr(
        "word/footer1.xml",
        f"{X}<w:ftr {NS}>{para(r('Yellow', 'unsure', size=16) + r(' marks a word the reader was not sure of. ', soft=True, size=16) + r('Red', 'wrong', size=16) + r(' marks a word a person said is wrong. Check them against the paper.', soft=True, size=16))}</w:ftr>",
    )
    z.writestr("word/styles.xml", styles)
    z.writestr("word/document.xml", f"{X}<w:document {NS}><w:body>{''.join(out)}</w:body></w:document>")
    z.close()
    return f.getvalue()
