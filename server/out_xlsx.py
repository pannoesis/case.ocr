"""A paper as an Excel file: its questions on one sheet, every table on its own, lines that end in an amount in columns, the rest of the writing on another.

Text is always written as text, so nothing in a paper can become a formula. A doubtful value stays text, on yellow, and is listed on
the last sheet with the place it stands.
"""

import io
import re
import zipfile
from datetime import date
from xml.sax.saxutils import escape

from cells import day, ethiopic, number
from say import grid, lines, note, piece, plain, question, runs, tidy, words

X = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
M = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
bad = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff\ud800-\udfff]")


def letters(c):
    s = ""
    c += 1
    while c:
        c, q = divmod(c - 1, 26)
        s = chr(65 + q) + s
    return s


class Styles:
    def __init__(self):
        self.forms, self.all = {}, [("", False, False, False, False)]

    def get(self, form="", doubt=False, head=False, quote=False, soft=False):
        k = (form, doubt, head, quote, soft)
        if form and form not in self.forms:
            self.forms[form] = 164 + len(self.forms)
        if k not in self.all:
            self.all.append(k)
        return self.all.index(k)

    def xml(self):
        x = "".join(
            f'<xf numFmtId="{self.forms.get(f, 0)}" fontId="{1 if h else 2 if s else 0}" fillId="{2 if d else 0}" borderId="{1 if h else 0}" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1"{' quotePrefix="1"' if q else ""}><alignment vertical="top" wrapText="1"/></xf>'
            for f, d, h, q, s in self.all
        )
        font = lambda e="": f'<font>{e}<sz val="11"/><name val="Ebrima"/><family val="2"/></font>'
        return (
            f'{X}<styleSheet {M}><numFmts count="{len(self.forms)}">{"".join(f'<numFmt numFmtId="{i}" formatCode="{escape(f, {chr(34): "&quot;"})}"/>' for f, i in self.forms.items())}</numFmts>'.replace(
                '<numFmts count="0"></numFmts>', ""
            )
            + f'<fonts count="3">{font()}{font("<b/>")}<font><sz val="11"/><color rgb="FF6B6B6B"/><name val="Ebrima"/><family val="2"/></font></fonts><fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill><fill><patternFill patternType="solid"><fgColor rgb="FFFFF2B3"/><bgColor indexed="64"/></patternFill></fill></fills><borders count="2"><border><left/><right/><top/><bottom/><diagonal/></border><border><left/><right/><top/><bottom style="thin"><color rgb="FF9A9A9A"/></bottom><diagonal/></border></borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="{len(self.all)}">{x}</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
        )


class Sheet:
    def __init__(self, name, styles, head=0):
        self.name, self.st, self.rows, self.merge, self.wide, self.head = name, styles, {}, [], {}, head

    def put(self, y, x, t, form="", value=None, **st):
        """Text, or a number with its format. The length counts for the width of the column."""
        t = bad.sub("", t)[:32000]
        if value is None and not t and not st.get("doubt"):
            return
        s = self.st.get(form, quote=value is None and t[:1] in "=+-@\t'" and bool(t), **st)
        a = f"{letters(x)}{y + 1}"
        c = (
            f'<c r="{a}" s="{s}"><v>{value}</v></c>'
            if value is not None
            else f'<c r="{a}" s="{s}" t="inlineStr"><is><t xml:space="preserve">{escape(t)}</t></is></c>'
        )
        self.rows.setdefault(y, {})[x] = c
        self.wide[x] = max(self.wide.get(x, 8), min(60, max(map(len, t.split("\n"))) * 1.25 + 2))

    def xml(self, first):
        cols = "".join(
            f'<col min="{x + 1}" max="{x + 1}" width="{w:.1f}" customWidth="1"/>' for x, w in sorted(self.wide.items())
        )
        pane = (
            f'<pane ySplit="{self.head}" topLeftCell="A{self.head + 1}" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft"/>'
            if self.head
            else ""
        )
        return (
            f'{X}<worksheet {M}><sheetViews><sheetView{' tabSelected="1"' if first else ""} workbookViewId="0">{pane}</sheetView></sheetViews><sheetFormatPr defaultRowHeight="16"/>{f"<cols>{cols}</cols>" if cols else ""}<sheetData>'
            + "".join(
                f'<row r="{y + 1}">{"".join(c for _, c in sorted(r.items()))}</row>'
                for y, r in sorted(self.rows.items())
            )
            + "</sheetData>"
            + (
                f'<mergeCells count="{len(self.merge)}">{"".join(f'<mergeCell ref="{m}"/>' for m in self.merge)}</mergeCells>'
                if self.merge
                else ""
            )
            + '<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/></worksheet>'
        )


LOW = ("unsure", "wrong")  # what stays text on yellow


def xlsx(j, P, marks):
    st = Styles()
    out, notes = [], []
    foreign = not any(ethiopic(r["text"]) for p in P for b in p["blocks"] for r in runs(b))
    many = len(P) > 1

    def value(s, y, x, rs, asked, text=None, star=False, **k):
        """One value into its cell: a number or a date only when no word of it is doubtful."""
        W = words(rs)
        low = [w for w, q in W if q in LOW]
        t = plain(rs, False) if text is None else text
        if low or any(q == "unread" for _, q in W):
            s.put(y, x, t, doubt=marks, **k)
            notes.append((s, y, x, t, low))
            return
        if "\n" not in t:
            if d := day(t, asked, foreign):
                s.put(y, x, "2024-01-01", "yyyy-mm-dd", (d - date(1899, 12, 30)).days, **k)
                return
            if n := number(t.lstrip("*# =") if star else t, asked):
                s.put(y, x, f"{t}  ", n[1], n[0], **k)
                return
        s.put(y, x, t, **k)

    F = [(p, b) for p in P for b in p["blocks"] if b["type"] == "field"]
    o = int(many)
    if F:
        s = Sheet("Fields", st, 1)
        out.append(s)
        for x, t in enumerate((["Page"] if many else []) + ["Field", "Answer", "Note"]):
            s.put(0, x, t, head=True)
        for y, (p, b) in enumerate(F, 1):
            q = question(b)
            asked = tidy(plain(q, False))
            if many:
                s.put(y, 0, str(p["n"]), "0", p["n"])
            low = [w for w, k in words(q) if k in LOW]
            s.put(y, o, asked, doubt=marks and bool(low))
            if low:
                notes.append((s, y, o, asked, low))
            n = {
                "[signature]": "Signature",
                "[blank]": "Blank",
                "[unclear]": "Unclear, see the paper",
                "[wrong]": "Marked as wrong",
            }.get(note(b), "")
            picked = [z for z in b["options"] if z["on"]]
            more = []
            if b["options"]:
                more = [
                    plain(z["runs"], False) + {True: ": ticked", False: ": not ticked", None: ": not certain"}[z["on"]]
                    for z in b["options"]
                ]
                if not b["answer"]:
                    b = {**b, "answer": [r for z in picked for r in z["runs"]]}
            if b["answer"] and n != "Signature":
                value(s, y, o + 1, b["answer"], asked)
            s.put(y, o + 2, ", ".join([n] * bool(n) + more), soft=True)
    T = [(p, b) for p in P for b in p["blocks"] if b["type"] == "table" and b["cells"]]
    for i, (p, b) in enumerate(T, 1):
        G = grid(b)
        s = Sheet(f"Table {i}" + (f", page {p['n']}" if many else ""), st, 1 if b["n_rows"] > 2 else 0)
        out.append(s)
        heads = {}
        for c in b["cells"]:  # a head may stand over several columns
            if c["row"] == 0:
                for x in range(c["col"], c["col"] + c["cols"]):
                    heads[x] = plain(c["runs"], False)
        for y, row in enumerate(G):
            side = (
                plain(row[0]["runs"], False) if row and row[0] and b["n_cols"] == 2 else ""
            )  # in a table of two columns the left one asks
            for x, c in enumerate(row):
                if not c:
                    continue
                t = "\n".join(plain(l, False) for l in lines(c))
                value(
                    s,
                    y,
                    x,
                    c["runs"],
                    f"{heads.get(x, '')} {side if x else ''}" if y else "",
                    t,
                    **(dict(head=True) if y == 0 and b["n_rows"] > 2 else {}),
                )
                if c["rows"] > 1 or c["cols"] > 1:
                    s.merge.append(
                        f"{letters(x)}{y + 1}:{letters(min(x + c['cols'], b['n_cols']) - 1)}{min(y + c['rows'], b['n_rows'])}"
                    )
    A = [(p, p["amounts"]) for p in P if p.get("amounts")]
    used = set()
    if A:  # a receipt: name, quantity, price and amount, each in its own column, so that it adds up
        s = Sheet("Amounts", st, 1)
        out.append(s)
        cols = max((a["cols"] for _, a in A), key=len)
        y = 0
        for x, t in enumerate((["Page"] if many else []) + cols):
            s.put(0, x, t, head=True)
        for p, a in A:
            for r in a["rows"]:
                y += 1
                if many:
                    s.put(y, 0, str(p["n"]), "0", p["n"])
                for t, c in zip(a["cols"], r):
                    used |= {(p["n"], q[0]) for q in c}
                    if c:
                        value(s, y, o + cols.index(t), piece(p, c), "" if t == "Item" else t, star=t != "Item")
    L = [
        (p, b)
        for p in P
        for i, b in [(-1, dict(type="message", runs=[], message=p["message"]))] * bool(p["message"])
        + [*enumerate(p["blocks"])]
        if b["type"] not in ("field", "table") and (p["n"], i) not in used
    ]
    if L or not out:
        s = Sheet("Text", st, 1)
        out.append(s)
        for x, t in enumerate((["Page"] if many else []) + ["Text"]):
            s.put(0, x, t, head=True)
        for y, (p, b) in enumerate(L, 1):
            if many:
                s.put(y, 0, str(p["n"]), "0", p["n"])
            W = words(b["runs"])
            low = [w for w, k in W if k in LOW]
            blind = any(k == "unread" for _, k in W)
            t = b.get("message") or ("[picture]" if b["type"] == "picture" else plain(b["runs"], False))
            s.put(y, o, t, doubt=marks and (bool(low) or blind))
            if low or blind:
                notes.append((s, y, o, t, low))
    if notes and marks:
        s = Sheet("Check these", st, 1)
        out.append(s)
        for x, t in enumerate(("Sheet", "Cell", "As read", "Doubtful")):
            s.put(0, x, t, head=True)
        for y, (q, a, b, t, low) in enumerate(notes, 1):
            for x, v in enumerate((q.name, f"{letters(b)}{a + 1}", t, " ".join(low) or "not read")):
                s.put(y, x, v)
        s.put(
            len(notes) + 2,
            0,
            "Yellow marks what the reader was not sure of or could not read, and what was marked as wrong. A number stays text until you have checked it.",
            soft=True,
        )
        s.wide[0] = 20
        s.merge.append(f"A{len(notes) + 3}:D{len(notes) + 3}")
    f = io.BytesIO()
    z = zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED)
    ct = "application/vnd.openxmlformats-officedocument.spreadsheetml"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    pk = "http://schemas.openxmlformats.org/package/2006"
    N = range(1, len(out) + 1)
    z.writestr(
        "[Content_Types].xml",
        f'{X}<Types xmlns="{pk}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{ct}.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="{ct}.styles+xml"/>'
        + "".join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{ct}.worksheet+xml"/>' for i in N)
        + "</Types>",
    )
    z.writestr(
        "_rels/.rels",
        f'{X}<Relationships xmlns="{pk}/relationships"><Relationship Id="rId1" Type="{rel}/officeDocument" Target="xl/workbook.xml"/></Relationships>',
    )
    z.writestr(
        "xl/workbook.xml",
        f"{X}<workbook {M}><sheets>"
        + "".join(f'<sheet name="{escape(s.name)}" sheetId="{i}" r:id="rId{i}"/>' for i, s in zip(N, out))
        + "</sheets></workbook>",
    )
    z.writestr(
        "xl/_rels/workbook.xml.rels",
        f'{X}<Relationships xmlns="{pk}/relationships">'
        + "".join(f'<Relationship Id="rId{i}" Type="{rel}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in N)
        + f'<Relationship Id="rId{len(out) + 1}" Type="{rel}/styles" Target="styles.xml"/></Relationships>',
    )
    for i, s in zip(N, out):
        z.writestr(f"xl/worksheets/sheet{i}.xml", s.xml(i == 1))
    z.writestr("xl/styles.xml", st.xml())
    z.close()
    return f.getvalue()
