"""What a paper says, written out: Markdown, plain text, HTML, Word. JSON is the result itself.

An unsure word is written `word[?]`; what was found and not read is written [unread]; a signature line that bears ink, [signature].
"""

import html
import io
import re
import zipfile

UNSURE = 0.80  # on real handwriting by new writers about four in ten words under this are wrong; page.html marks up to .9 faintly
esc = html.escape


def words(rs, marks=True, lim=UNSURE):
    """[(text, kind)]: kind '' sure, 'unsure', 'unread'."""
    out = []
    for r in rs:
        if r.get("unread"):
            out.append(("[unread]", "unread"))
        for w, c in r["words"]:
            out.append((w, "unsure" if marks and c < lim and any(x.isalnum() for x in w) else ""))
    return out


def plain(rs, marks=True):
    return " ".join(w + ("[?]" if k == "unsure" else "") for w, k in words(rs, marks))


def cell_lines(c):
    out, b = [], {0, *c.get("breaks", [])}
    for i, r in enumerate(c["runs"]):
        if i in b or not out:
            out.append([])
        out[-1].append(r)
    return out


def question(b):
    """(number and label, answer words or a note). The second language of a question follows a stroke."""
    n = b["number"]
    l = b["label"] + ([dict(text="/", conf=1, words=[["/", 1]], unread=False)] + b["second"] if b["second"] else [])
    return n + l


def note(b):
    if b["sign"] and (b["answer"] and all(r["unread"] or r["conf"] < 0.9 for r in b["answer"])):
        return "[signature]"
    if b["blank"]:
        return "[blank]"
    if b.get("unclear"):
        return "[unclear]"  # no room seen for an answer: we do not claim there is none
    return ""


def tidy(t):
    return re.sub(r"[\s:፡፦፥/–—-]+(?=(\[\?\])?$)", "", t).strip()


def grid(t):
    """Rows of (cell or None): a merged cell stands once, at its top left."""
    G = [[None] * t["n_cols"] for _ in range(t["n_rows"])]
    for c in t["cells"]:
        if c["row"] < t["n_rows"] and c["col"] < t["n_cols"]:
            G[c["row"]][c["col"]] = c
    return G


def markdown(pages, marks=True):
    out = []
    md = lambda s: re.sub(r"([\\`*_|<>#])", r"\\\1", s)
    for p in pages:
        if len(pages) > 1:
            out.append(f"<!-- page {p['n']} -->")
        if p.get("status") != "read":
            out.append(f"*[{p['message']}]*")
        for b in p["blocks"]:
            k = b["type"]
            if k == "table":
                rows = [
                    ["<br>".join(md(plain(l, marks)) for l in cell_lines(c)) if c else "" for c in r] for r in grid(b)
                ]
                out.append(
                    "\n".join(
                        ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * b["n_cols"]]
                        + ["| " + " | ".join(r) + " |" for r in rows[1:]]
                    )
                )
            elif k == "field":
                a = note(b) or md(plain(b["answer"], marks))
                q = md(tidy(plain(question(b), marks)))
                s = f"**{q}:** {a}" if q else a
                if b["options"]:
                    s = (
                        s.rstrip()
                        + " "
                        + "  ".join(
                            ("☐? " if o["on"] is None else "☑ " if o["on"] else "☐ ") + md(plain(o["runs"], marks))
                            for o in b["options"]
                        )
                    )
                out.append(s.strip() + "  ")
            elif k == "picture":
                out.append("*[picture]*")
            elif k == "heading":
                out.append("## " + md(plain(b["runs"], marks)))
            else:
                out.append(md(plain(b["runs"], marks)))
    return re.sub(r"  \n\n(?=\*\*)", "  \n", "\n\n".join(out)) + "\n"


def text(pages, marks=True):
    out = []
    for p in pages:
        if len(pages) > 1:
            out.append(f"--- page {p['n']} ---")
        if p.get("status") != "read":
            out.append(f"[{p['message']}]")
        for b in p["blocks"]:
            k = b["type"]
            if k == "table":
                out.append(
                    "\n".join(
                        "\t".join(" / ".join(plain(l, marks) for l in cell_lines(c)) if c else "" for c in r)
                        for r in grid(b)
                    )
                )
            elif k == "field":
                s = tidy(plain(question(b), marks))
                a = note(b) or plain(b["answer"], marks)
                s = f"{s}: {a}" if s else a
                if b["options"]:
                    s = (
                        s.rstrip()
                        + " "
                        + "  ".join(
                            ("[?] " if o["on"] is None else "[x] " if o["on"] else "[ ] ") + plain(o["runs"], marks)
                            for o in b["options"]
                        )
                    )
                out.append(s)
            elif k == "picture":
                out.append("[picture]")
            else:
                out.append(plain(b["runs"], marks))
    return "\n".join(out) + "\n"


def spans(rs, marks):
    return " ".join(f'<mark class="{k}">{esc(w)}</mark>' if k else esc(w) for w, k in words(rs, marks))


STYLE = """body{font:16px/1.6 "Noto Sans Ethiopic","Nyala","Ebrima",system-ui,sans-serif;max-width:52rem;margin:2rem auto;padding:0 1rem;color:#1c1c1e;background:#fff}
h2{font-size:1.15rem;margin:.6rem 0}table{border-collapse:collapse;margin:1rem 0;width:100%}td,th{border:1px solid #b9b9c0;padding:.3rem .5rem;text-align:left;vertical-align:top;font-weight:400}tr:first-child td{font-weight:600}
dl{display:grid;grid-template-columns:minmax(9rem,18rem) 1fr;gap:.25rem 1rem;margin:.6rem 0}dt{color:#5a5a62}dd{margin:0;border-bottom:1px dotted #b9b9c0}
mark{background:#ffe9a8;color:inherit}mark.unread{background:none;border:1px dashed #a33;padding:0 .3rem;color:#a33}.note{color:#85858d}
section+section{border-top:1px solid #ddd;margin-top:2rem;padding-top:1rem}"""


def html_page(pages, title, marks=True):
    out = [f'<!doctype html><html lang="am"><meta charset="utf-8"><title>{esc(title)}</title><style>{STYLE}</style>']
    for p in pages:
        out.append("<section>")
        lst = False
        if p.get("status") != "read":
            out.append(f'<p class="note">{esc(p["message"])}</p>')
        for b in p["blocks"]:
            k = b["type"]
            if (k == "field") != lst:
                out.append("<dl>" if k == "field" else "</dl>")
                lst = k == "field"
            if k == "table":
                out.append("<table>")
                for i in range(b["n_rows"]):
                    out.append(
                        "<tr>"
                        + "".join(
                            f"<td{f' colspan={c["cols"]}' if c['cols'] > 1 else ''}{f' rowspan={c["rows"]}' if c['rows'] > 1 else ''}>"
                            + "<br>".join(spans(l, marks) for l in cell_lines(c))
                            + "</td>"
                            for c in b["cells"]
                            if c["row"] == i
                        )
                        + "</tr>"
                    )
                out.append("</table>")
            elif k == "field":
                a = f'<span class="note">{esc(note(b))}</span>' if note(b) else spans(b["answer"], marks)
                a += " ".join(
                    ("&#9744;? " if o["on"] is None else "&#9745; " if o["on"] else "&#9744; ")
                    + spans(o["runs"], marks)
                    for o in b["options"]
                )
                out.append(f"<dt>{spans(question(b), marks)}</dt><dd>{a}</dd>")
            elif k == "picture":
                out.append('<p class="note">[picture]</p>')
            else:
                out.append(
                    f"<h2>{spans(b['runs'], marks)}</h2>" if k == "heading" else f"<p>{spans(b['runs'], marks)}</p>"
                )
        out.append(("</dl>" if lst else "") + "</section>")
    return "\n".join(out)


def docx(pages, title, marks=True):
    """A Word file made by hand: the few parts Word needs, nothing installed."""
    W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'

    def r(t, k="", bold=False, grey=False):
        t = "".join(c for c in t if c in "\t\n" or ord(c) >= 32)
        return f'<w:r><w:rPr><w:rFonts w:ascii="Nyala" w:hAnsi="Nyala" w:eastAsia="Nyala" w:cs="Nyala"/>{"<w:b/>" if bold else ""}{'<w:color w:val="777777"/>' if grey or k == "unread" else ""}{'<w:highlight w:val="yellow"/>' if k == "unsure" else ""}</w:rPr><w:t xml:space="preserve">{esc(t, quote=False)}</w:t></w:r>'

    def rs(v, bold=False):
        return "".join(r(w, k, bold) + r(" ") for w, k in words(v, marks))

    para = lambda x, st="": f"<w:p>{f'<w:pPr><w:pStyle w:val="{st}"/></w:pPr>' if st else ''}{x}</w:p>"
    out = []
    for i, p in enumerate(pages):
        if i:
            out.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
        if p.get("status") != "read":
            out.append(para(r(p["message"], grey=True)))
        for b in p["blocks"]:
            k = b["type"]
            if k == "table":
                n = max(1, b["n_cols"])
                t = [
                    '<w:tbl><w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>'
                    + "".join(
                        f'<w:{e} w:val="single" w:sz="4" w:color="999999"/>'
                        for e in ("top", "left", "bottom", "right", "insideH", "insideV")
                    )
                    + "</w:tblBorders></w:tblPr><w:tblGrid>"
                    + f'<w:gridCol w:w="{9000 // n}"/>' * n
                    + "</w:tblGrid>"
                ]
                own = {(c["row"] + a, c["col"]): (c, a) for c in b["cells"] for a in range(c["rows"])}
                for y in range(b["n_rows"]):
                    t.append("<w:tr>")
                    x = 0
                    while x < n:
                        c, a = own.get((y, x), (None, 0))
                        w = max(1, min(c["cols"], n - x)) if c else 1
                        body = "".join(para(rs(l, y == 0)) for l in cell_lines(c)) if c and not a else ""
                        t.append(
                            f'<w:tc><w:tcPr><w:tcW w:w="{9000 // n * w}" w:type="dxa"/>{f'<w:gridSpan w:val="{w}"/>' if w > 1 else ""}{("<w:vMerge/>" if a else '<w:vMerge w:val="restart"/>') if c and c["rows"] > 1 else ""}</w:tcPr>{body or "<w:p/>"}</w:tc>'
                        )
                        x += w
                    t.append("</w:tr>")
                out.append("".join(t) + "</w:tbl><w:p/>")
            elif k == "field":
                a = r(note(b), grey=True) if note(b) else rs(b["answer"])
                a += "".join(
                    r("☐? " if o["on"] is None else "☑ " if o["on"] else "☐ ") + rs(o["runs"]) for o in b["options"]
                )
                q = question(b)
                out.append(para(rs(q, True) + (r("  ") if q else "") + a))
            elif k == "picture":
                out.append(para(r("[picture]", grey=True)))
            else:
                out.append(para(rs(b["runs"]), "Heading2" if k == "heading" else ""))
    f = io.BytesIO()
    z = zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED)
    x = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    ct = "application/vnd.openxmlformats-officedocument.wordprocessingml"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    z.writestr(
        "[Content_Types].xml",
        f'{x}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="{ct}.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="{ct}.styles+xml"/></Types>',
    )
    z.writestr(
        "_rels/.rels",
        f'{x}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="word/document.xml"/></Relationships>',
    )
    z.writestr(
        "word/_rels/document.xml.rels",
        f'{x}<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="{rel}/styles" Target="styles.xml"/></Relationships>',
    )
    z.writestr(
        "word/styles.xml",
        f'{x}<w:styles {W}><w:docDefaults><w:rPrDefault><w:rPr><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="80"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style><w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:pPr><w:keepNext/><w:jc w:val="center"/><w:outlineLvl w:val="1"/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style></w:styles>',
    )
    z.writestr(
        "word/document.xml",
        f'{x}<w:document {W}><w:body>{"".join(out)}<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1000" w:right="1000" w:bottom="1000" w:left="1000" w:header="500" w:footer="500" w:gutter="0"/></w:sectPr></w:body></w:document>',
    )
    z.close()
    return f.getvalue()
